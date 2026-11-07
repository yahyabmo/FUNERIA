(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("viewer-data").textContent);
  const slider = document.getElementById("slice");
  const mode = document.getElementById("mode");
  const opacity = document.getElementById("opacity");
  const object = document.getElementById("object");
  const magnification = document.getElementById("zoom");
  const detailWindow = document.getElementById("detail-window");
  const play = document.getElementById("play");
  const status = document.getElementById("slice-status");
  const error = document.getElementById("load-error");
  const context = document.getElementById("context");
  const detail = document.getElementById("detail");
  const [y0, y1] = data.crop.y;
  const [x0, x1] = data.crop.x;
  context.width = data.width;
  context.height = data.height;
  detail.width = x1 - x0;
  detail.height = y1 - y0;
  slider.max = data.frames.length - 1;
  data.objectIds.forEach((id, index) => object.add(new Option(`ID ${id}`, index + 1)));
  let generation = 0;
  let playing = false;
  let timer;
  let current;
  const cache = new Map();
  const showPoints = document.getElementById("show-points");
  const showMasks = document.getElementById("show-masks");

  function stop() {
    playing = false;
    clearTimeout(timer);
    play.textContent = "Lecture";
  }

  function load(path) {
    if (!cache.has(path)) {
      cache.set(path, new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(`Image inaccessible : ${path}`));
        image.src = path;
      }));
      if (cache.size > 9) cache.delete(cache.keys().next().value);
    }
    return cache.get(path);
  }

  async function render() {
    clearTimeout(timer);
    const request = ++generation;
    const frame = data.frames[Number(slider.value)];
    current = frame;
    status.textContent = `Chargement Z=${frame.z}...`;
    error.textContent = "";
    try {
      let focus = null;
      let [background, overlay, codes] = await Promise.all([
        load(frame.image), mode.value === "image" ? null : load(frame[mode.value]),
        object.value === "all" ? null : load(frame.labels),
      ]);
      if (request !== generation) return;
      const full = context.getContext("2d");
      const zoom = detail.getContext("2d");
      full.imageSmoothingEnabled = zoom.imageSmoothingEnabled = false;
      full.drawImage(background, 0, 0);
      full.strokeStyle = "#22e4ed";
      full.lineWidth = 2;
      full.strokeRect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2);
      zoom.globalAlpha = 1;
      zoom.drawImage(background, x0, y0, x1 - x0, y1 - y0, 0, 0, detail.width, detail.height);
      if (codes) {
          const filtered = document.createElement("canvas");
          filtered.width = detail.width;
          filtered.height = detail.height;
          const ctx = filtered.getContext("2d", {willReadFrequently: true});
          ctx.drawImage(codes, 0, 0);
          const labels = ctx.getImageData(0, 0, filtered.width, filtered.height).data;
          ctx.clearRect(0, 0, filtered.width, filtered.height);
          if (overlay) ctx.drawImage(overlay, 0, 0);
          const pixels = ctx.getImageData(0, 0, filtered.width, filtered.height);
          let count = 0, sumX = 0, sumY = 0;
          for (let i = 0; i < labels.length; i += 4) {
            const id = labels[i] * 65536 + labels[i + 1] * 256 + labels[i + 2];
            if (id !== Number(object.value)) pixels.data[i + 3] = 0;
            else {
              count++;
              sumX += (i / 4) % detail.width;
              sumY += Math.floor(i / 4 / detail.width);
            }
          }
          if (count) focus = {x: sumX / count, y: sumY / count};
          ctx.putImageData(pixels, 0, 0);
          if (overlay) overlay = filtered;
      }
      if (overlay) {
        zoom.globalAlpha = Number(opacity.value) / 100;
        zoom.drawImage(overlay, 0, 0);
      }
      zoom.globalAlpha = 1;
      for (const point of (data.promptsByZ || {})[frame.z] || []) {
        const mask = point.kind === "mask_anchor";
        if (!(mask ? showMasks.checked : showPoints.checked)) continue;
        for (const [ctx, dx, dy] of [[zoom, 0, 0], [full, x0, y0]]) {
          const x = point.x + dx + 0.5, y = point.y + dy + 0.5;
          ctx.strokeStyle = mask ? "#22e4ed" : "#ff42cf";
          ctx.lineWidth = 1;
          ctx.beginPath();
          if (mask) {
            ctx.moveTo(x - 2, y); ctx.lineTo(x + 2, y);
            ctx.moveTo(x, y - 2); ctx.lineTo(x, y + 2);
          } else ctx.arc(x, y, 1.5, 0, 2 * Math.PI);
          ctx.stroke();
        }
      }
      detailWindow.style.height = `${detailWindow.clientWidth}px`;
      detail.style.width = `${Number(magnification.value) * 100}%`;
      const scale = detail.getBoundingClientRect().width / detail.width;
      const center = focus || {x: detail.width / 2, y: detail.height / 2};
      detailWindow.scrollLeft = center.x * scale - detailWindow.clientWidth / 2;
      detailWindow.scrollTop = center.y * scale - detailWindow.clientHeight / 2;
      if (focus && Number(magnification.value) > 1) {
        full.strokeStyle = "#ffd04a";
        full.beginPath();
        full.arc(x0 + focus.x, y0 + focus.y, 8, 0, 2 * Math.PI);
        full.stroke();
      }
      status.textContent = `Z=${frame.z} (${Number(slider.value) + 1}/${data.frames.length})`;
      document.getElementById("visible-ids").textContent =
        `IDs initiaux visibles : ${frame.initial.join(", ") || "aucun"} | ` +
        `IDs ajoutes ensuite visibles : ${frame.new.join(", ") || "aucun"}`;
      if (object.value !== "all") {
        const id = data.objectIds[Number(object.value) - 1];
        const visible = frame.initial.includes(id) || frame.new.includes(id);
        document.getElementById("visible-ids").textContent +=
          ` | Filtre ID ${id} : ${visible ? "masque present" : "aucun masque sur cette coupe"}`;
      }
      if (playing) {
        if (Number(slider.value) === data.frames.length - 1) stop();
        else timer = setTimeout(() => { slider.value = Number(slider.value) + 1; render(); }, 200);
      }
    } catch (failure) {
      if (request !== generation) return;
      stop();
      status.textContent = `Z=${frame.z} indisponible`;
      context.getContext("2d").clearRect(0, 0, context.width, context.height);
      detail.getContext("2d").clearRect(0, 0, detail.width, detail.height);
      error.textContent = failure.message;
    }
  }

  slider.addEventListener("input", () => { stop(); render(); });
  mode.addEventListener("change", render);
  opacity.addEventListener("input", render);
  object.addEventListener("change", render);
  magnification.addEventListener("change", render);
  showPoints.addEventListener("change", render);
  showMasks.addEventListener("change", render);
  window.addEventListener("resize", render);
  play.addEventListener("click", () => {
    if (playing) stop();
    else {
      if (current === data.frames[data.frames.length - 1]) slider.value = 0;
      playing = true;
      play.textContent = "Pause";
      render();
    }
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  render();
})();
