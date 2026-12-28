/* OCT-Rescue : inférence dans le navigateur (onnxruntime-web).
 *
 * Reproduit le prétraitement et le post-traitement de la démo Flask (app.py) :
 *   - niveaux de gris (Pillow : L = 0,299 R + 0,587 G + 0,114 B)
 *   - réduction d'image identique à Pillow (rééchantillonnage avec anti-crénelage, calcul en entiers)
 *   - ResNet18 + Grad-CAM, SmallCNN, régression softmax, autoencodeur (score top 5 %)
 * Les images restent dans le navigateur : rien n'est envoyé à un serveur.
 */
const OCT = (() => {
  const CLASSES = ["CNV", "DRUSEN", "NORMAL"];
  const MOY = [0.485, 0.456, 0.406], ETD = [0.229, 0.224, 0.225];     // normalisation ImageNet (ResNet18)
  const BASE = new URL(".", document.baseURI).href;
  let config = null;
  const sessions = {};
  let pret = null;

  /* ------------------------------------------------------------------ chargement des modèles */
  const MODELES = [
    ["resnet", "models/resnet18.onnx"],
    ["smallcnn", "models/smallcnn.onnx"],
    ["softmax", "models/softmax.onnx"],
    ["ae", "models/autoencodeur.onnx"],
  ];

  async function telecharger(url, surProgres) {
    const rep = await fetch(url);
    if (!rep.ok) throw new Error("Modèle introuvable : " + url);
    const total = +rep.headers.get("Content-Length") || 0;
    if (!rep.body || !total) { const b = new Uint8Array(await rep.arrayBuffer()); surProgres(b.length, b.length); return b; }
    const lecteur = rep.body.getReader(), morceaux = []; let recu = 0;
    for (;;) {
      const { done, value } = await lecteur.read();
      if (done) break;
      morceaux.push(value); recu += value.length; surProgres(recu, total);
    }
    const tout = new Uint8Array(recu); let pos = 0;
    for (const m of morceaux) { tout.set(m, pos); pos += m.length; }
    return tout;
  }

  /** Charge onnxruntime et les 4 modèles. surProgres(fraction 0..1) est appelé pendant le téléchargement. */
  function charger(surProgres = () => {}) {
    if (pret) return pret;
    pret = (async () => {
      // le chargeur est fourni en .js (et non .mjs) : tous les hébergeurs le servent avec le bon type MIME
      ort.env.wasm.wasmPaths = { mjs: BASE + "vendor/ort-wasm-simd-threaded.js", wasm: BASE + "vendor/ort-wasm-simd-threaded.wasm" };
      ort.env.wasm.numThreads = 1;                    // un seul fil : pas besoin d'isolation cross-origin
      config = await (await fetch("models/config.json")).json();
      const tailles = {}, recus = {};
      const maj = () => {
        const t = Object.values(tailles).reduce((a, b) => a + b, 0), r = Object.values(recus).reduce((a, b) => a + b, 0);
        surProgres(t ? Math.min(r / t, 1) : 0);
      };
      await Promise.all(MODELES.map(async ([cle, url]) => {
        const octets = await telecharger(url, (r, t) => { recus[cle] = r; tailles[cle] = t; maj(); });
        sessions[cle] = await ort.InferenceSession.create(octets, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      }));
      surProgres(1);
    })();
    pret.catch(() => { pret = null; });
    return pret;
  }

  /* ------------------------------------------------------------------ lecture de l'image */
  const estTiff = (octets, nom, type) =>
    /\.tiff?$/i.test(nom) || type === "image/tiff" ||
    (octets[0] === 0x49 && octets[1] === 0x49 && octets[2] === 0x2a && octets[3] === 0) ||
    (octets[0] === 0x4d && octets[1] === 0x4d && octets[2] === 0 && octets[3] === 0x2a);

  /** Fichier -> { w, h, gris: Uint8Array(w*h) } (conversion « L » de Pillow). */
  async function lireImage(fichier) {
    const tampon = await fichier.arrayBuffer();
    let rgba, w, h;
    if (estTiff(new Uint8Array(tampon, 0, 4), fichier.name, fichier.type)) {
      if (typeof UTIF === "undefined") throw new Error("Lecteur TIFF indisponible.");
      const ifds = UTIF.decode(tampon);
      if (!ifds.length) throw new Error("Fichier TIFF illisible.");
      UTIF.decodeImage(tampon, ifds[0]);
      rgba = UTIF.toRGBA8(ifds[0]); w = ifds[0].width; h = ifds[0].height;
    } else {
      let bmp;
      try { bmp = await createImageBitmap(new Blob([tampon]), { colorSpaceConversion: "none" }); }
      catch (e) { throw new Error("Ce fichier n'est pas une image lisible (PNG, JPEG, TIFF…)."); }
      w = bmp.width; h = bmp.height;
      const c = document.createElement("canvas"); c.width = w; c.height = h;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(bmp, 0, 0);
      rgba = ctx.getImageData(0, 0, w, h).data;
    }
    const gris = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < gris.length; i++, j += 4)
      gris[i] = (19595 * rgba[j] + 38470 * rgba[j + 1] + 7471 * rgba[j + 2] + 0x8000) >> 16;
    return { w, h, gris };
  }

  /* ------------------------------------------------------------------ réduction d'image comme Pillow */
  const bilineaire = (x) => { x = Math.abs(x); return x < 1 ? 1 - x : 0; };
  const bicubique = (x) => {                                  // a = -0,5 (valeur de Pillow)
    const a = -0.5; x = Math.abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
  };
  const FILTRES = { bilineaire: [bilineaire, 1], bicubique: [bicubique, 2] };

  function coefficients(tailleIn, tailleOut, filtre, support) {
    const echelle = tailleIn / tailleOut, fs = Math.max(echelle, 1), sup = support * fs, res = [];
    for (let xx = 0; xx < tailleOut; xx++) {
      const centre = (xx + 0.5) * echelle;
      let xmin = Math.trunc(centre - sup + 0.5); if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(centre + sup + 0.5); if (xmax > tailleIn) xmax = tailleIn;
      xmax -= xmin;
      const w = new Float64Array(xmax); let somme = 0;
      for (let x = 0; x < xmax; x++) { w[x] = filtre((x + xmin - centre + 0.5) / fs); somme += w[x]; }
      const k = new Int32Array(xmax);
      for (let x = 0; x < xmax; x++) {                         // coefficients en virgule fixe (22 bits), comme Pillow
        const v = somme !== 0 ? w[x] / somme : w[x];
        k[x] = Math.trunc(v * (1 << 22) + (v < 0 ? -0.5 : 0.5));
      }
      res.push({ xmin, k });
    }
    return res;
  }

  /** Réduit une image en niveaux de gris (Uint8Array) de (w, h) vers (W, H). type : "bicubique" (défaut de Pillow) ou "bilineaire". */
  function redimensionner(gris, w, h, W, H, type = "bicubique") {
    const [filtre, support] = FILTRES[type];
    let src = gris, sw = w, sh = h;
    const rond = (acc) => { const v = Math.floor((acc + (1 << 21)) / (1 << 22)); return v < 0 ? 0 : v > 255 ? 255 : v; };
    if (W !== sw) {                                            // passe horizontale
      const co = coefficients(sw, W, filtre, support), out = new Uint8Array(W * sh);
      for (let y = 0; y < sh; y++) for (let x = 0; x < W; x++) {
        const { xmin, k } = co[x]; let acc = 0;
        for (let i = 0; i < k.length; i++) acc += src[y * sw + xmin + i] * k[i];
        out[y * W + x] = rond(acc);
      }
      src = out; sw = W;
    }
    if (H !== sh) {                                            // passe verticale
      const co = coefficients(sh, H, filtre, support), out = new Uint8Array(sw * H);
      for (let y = 0; y < H; y++) {
        const { xmin, k } = co[y];
        for (let x = 0; x < sw; x++) {
          let acc = 0;
          for (let i = 0; i < k.length; i++) acc += src[(xmin + i) * sw + x] * k[i];
          out[y * sw + x] = rond(acc);
        }
      }
      src = out; sh = H;
    }
    return src;
  }

  /* ------------------------------------------------------------------ images de sortie */
  const jet = (a) => [
    Math.min(Math.max(1.5 - Math.abs(4 * a - 3), 0), 1),
    Math.min(Math.max(1.5 - Math.abs(4 * a - 2), 0), 1),
    Math.min(Math.max(1.5 - Math.abs(4 * a - 1), 0), 1)];
  const chaud = (a) => [
    Math.min(Math.max(3 * a, 0), 1), Math.min(Math.max(3 * a - 1, 0), 1), Math.min(Math.max(3 * a - 2, 0), 1)];

  /** Image (côté tx × ty) à partir d'une fonction (i) -> [r,g,b] en [0,1] ; renvoie une URL PNG « data: ». */
  function versPng(tx, ty, couleur) {
    const c = document.createElement("canvas"); c.width = tx; c.height = ty;
    const ctx = c.getContext("2d"), img = ctx.createImageData(tx, ty);
    for (let i = 0; i < tx * ty; i++) {
      const [r, g, b] = couleur(i);
      img.data[4 * i] = Math.round(Math.min(Math.max(r, 0), 1) * 255);
      img.data[4 * i + 1] = Math.round(Math.min(Math.max(g, 0), 1) * 255);
      img.data[4 * i + 2] = Math.round(Math.min(Math.max(b, 0), 1) * 255);
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return c.toDataURL("image/png");
  }

  const softmax = (z) => {
    const m = Math.max(...z), e = Array.from(z, (v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  };
  const resume = (p) => {
    const k = p.indexOf(Math.max(...p));
    return { classe: CLASSES[k], confiance: p[k], probabilites: Object.fromEntries(CLASSES.map((c, i) => [c, p[i]])) };
  };
  const tenseur = (donnees, forme) => new ort.Tensor("float32", donnees, forme);

  /* ------------------------------------------------------------------ les quatre modèles */
  async function resnet(g) {
    const T = 224, entree = redimensionner(g.gris, g.w, g.h, T, T, "bilineaire");       // T.Resize((224,224)) de torchvision
    const x = new Float32Array(3 * T * T);
    for (let c = 0; c < 3; c++) for (let i = 0; i < T * T; i++) x[c * T * T + i] = (entree[i] / 255 - MOY[c]) / ETD[c];
    const sortie = await sessions.resnet.run({ x: tenseur(x, [1, 3, T, T]) });
    const probas = softmax(sortie.logits.data), k = probas.indexOf(Math.max(...probas));

    // Grad-CAM : carte 7x7 de la classe prédite -> ReLU -> agrandissement bilinéaire -> normalisation min-max
    const cartes = sortie.cams.data, n = 7, carte7 = new Float32Array(n * n);
    for (let i = 0; i < n * n; i++) carte7[i] = Math.max(cartes[k * n * n + i], 0);
    const indices = [];
    for (let o = 0; o < T; o++) {
      const s = Math.max((o + 0.5) * (n / T) - 0.5, 0), i0 = Math.floor(s);
      indices.push([i0, Math.min(i0 + 1, n - 1), s - i0]);
    }
    const carte = new Float32Array(T * T); let mn = Infinity, mx = -Infinity;
    for (let y = 0; y < T; y++) for (let x2 = 0; x2 < T; x2++) {
      const [y0, y1, ly] = indices[y], [x0, x1, lx] = indices[x2];
      const v = (1 - ly) * ((1 - lx) * carte7[y0 * n + x0] + lx * carte7[y0 * n + x1]) +
                ly * ((1 - lx) * carte7[y1 * n + x0] + lx * carte7[y1 * n + x1]);
      carte[y * T + x2] = v; if (v < mn) mn = v; if (v > mx) mx = v;
    }
    for (let i = 0; i < carte.length; i++) carte[i] = (carte[i] - mn) / (mx - mn + 1e-8);

    const fond = redimensionner(g.gris, g.w, g.h, T, T, "bicubique");                    // image.resize((224,224)) de Pillow
    return {
      probas,
      gradcam: versPng(T, T, (i) => { const j = jet(carte[i]), f = fond[i] / 255; return [0.55 * f + 0.45 * j[0], 0.55 * f + 0.45 * j[1], 0.55 * f + 0.45 * j[2]]; }),
      gradcam_carte: versPng(T, T, (i) => jet(carte[i])),
      fond: versPng(T, T, (i) => [fond[i] / 255, fond[i] / 255, fond[i] / 255]),
      carte,
    };
  }

  async function smallcnn(g) {
    const T = 224, p = redimensionner(g.gris, g.w, g.h, T, T), x = Float32Array.from(p, (v) => v / 255);
    return softmax((await sessions.smallcnn.run({ x: tenseur(x, [1, 1, T, T]) })).logits.data);
  }

  async function regression(g) {
    const T = 64, p = redimensionner(g.gris, g.w, g.h, T, T), n = T * T, v = Float64Array.from(p, (u) => u / 255);
    let moy = 0; for (const u of v) moy += u; moy /= n;
    let ss = 0; for (const u of v) ss += (u - moy) ** 2;
    const etd = Math.sqrt(ss / (n - 1));                                                  // écart-type non biaisé, comme torch.std
    const x = Float32Array.from(v, (u) => (u - moy) / (etd + 1e-6));
    return softmax((await sessions.softmax.run({ x: tenseur(x, [1, n]) })).logits.data);
  }

  async function autoencodeur(g) {
    const T = config.img_ae, petit = redimensionner(g.gris, g.w, g.h, T, T), n = T * T;
    const x = Float32Array.from(petit, (v) => v / 255);
    const rec = (await sessions.ae.run({ x: tenseur(x, [1, 1, T, T]) })).reconstruction.data;
    const err = new Float32Array(n);
    for (let i = 0; i < n; i++) err[i] = (rec[i] - x[i]) ** 2;
    const k = Math.floor(0.05 * n), tri = Float32Array.from(err).sort();
    let s = 0; for (let i = n - k; i < n; i++) s += tri[i];
    const score = s / k, emax = tri[n - 1] + 1e-8;
    return {
      score,
      original_ae: versPng(T, T, (i) => [x[i], x[i], x[i]]),
      reconstruction: versPng(T, T, (i) => [rec[i], rec[i], rec[i]]),
      erreur: versPng(T, T, (i) => chaud(err[i] / emax)),
    };
  }

  /** Analyse une image : même structure de résultat que l'ancienne route /predict de Flask. */
  async function predire(fichier) {
    await charger();
    const g = await lireImage(fichier);
    const r = await resnet(g), pc = await smallcnn(g), ps = await regression(g), a = await autoencodeur(g);
    const principal = resume(Array.from(r.probas));
    return {
      ...principal,
      modeles: { resnet: principal, smallcnn: resume(pc), softmax: resume(ps) },
      score_anomalie: a.score, seuil: config.seuil, anomalie: a.score >= config.seuil,
      taille_originale: [g.w, g.h],
      apercu: versPng(g.w, g.h, (i) => [g.gris[i] / 255, g.gris[i] / 255, g.gris[i] / 255]),
      images: { gradcam: r.gradcam, gradcam_carte: r.gradcam_carte, fond: r.fond, original_ae: a.original_ae, reconstruction: a.reconstruction, erreur: a.erreur },
      _debug: { carte: r.carte },
    };
  }

  return { charger, predire, lireImage, redimensionner, CLASSES };
})();
