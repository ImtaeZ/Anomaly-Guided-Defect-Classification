const MAX_IMAGE_SIDE = 1200;
const MIN_CROP_SIDE = 8;
const MATTE = "#161b1c";
const MATTE_RGB = [22, 27, 28];

export function fitSize(width, height, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

export function cropSelection(start, end) {
  const x = Math.round(Math.min(start.x, end.x));
  const y = Math.round(Math.min(start.y, end.y));
  return {
    x, y,
    width: Math.round(Math.max(start.x, end.x)) - x,
    height: Math.round(Math.max(start.y, end.y)) - y,
  };
}

function pinBounds(points, crop) {
  if (points.length < 3) return null;
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  let twiceArea = 0;
  for (let i = 0; i < points.length; i++) {
    const point = points[i];
    const next = points[(i + 1) % points.length];
    left = Math.min(left, point.x);
    top = Math.min(top, point.y);
    right = Math.max(right, point.x);
    bottom = Math.max(bottom, point.y);
    twiceArea += point.x * next.y - point.y * next.x;
  }
  const x = Math.max(crop.x, Math.floor(left));
  const y = Math.max(crop.y, Math.floor(top));
  const width = Math.min(crop.x + crop.width, Math.ceil(right)) - x;
  const height = Math.min(crop.y + crop.height, Math.ceil(bottom)) - y;
  if (width < MIN_CROP_SIDE || height < MIN_CROP_SIDE || Math.abs(twiceArea) < 2) return null;
  return { x, y, width, height };
}

function tracePins(context, points, x, y, scale) {
  context.moveTo(x + points[0].x * scale, y + points[0].y * scale);
  for (const point of points.slice(1)) context.lineTo(x + point.x * scale, y + point.y * scale);
}

export function replaceBackground(image, color, tolerance, sample, transparent = false) {
  // Flood from the edges and the sampled pixel. Similar colors enclosed by
  // the pill's outline remain intact unless the operator samples them.
  const { data, width, height } = image;
  const seen = new Uint8Array(width * height);
  const queue = new Uint32Array(seen.length);
  const limit = 3 * tolerance ** 2;
  let end = 0;

  function visit(pixel) {
    if (seen[pixel]) return;
    seen[pixel] = 1;
    const i = pixel * 4;
    const distance = (data[i] - color[0]) ** 2 + (data[i + 1] - color[1]) ** 2
      + (data[i + 2] - color[2]) ** 2;
    if (distance > limit) return;
    queue[end++] = pixel;
    if (transparent) data[i + 3] = 0;
    else data.set(MATTE_RGB, i);
  }

  for (let x = 0; x < width; x++) {
    visit(x);
    visit((height - 1) * width + x);
  }
  for (let y = 0; y < height; y++) {
    visit(y * width);
    visit(y * width + width - 1);
  }
  if (sample.x >= 0 && sample.y >= 0 && sample.x < width && sample.y < height) {
    visit(sample.y * width + sample.x);
  }
  for (let start = 0; start < end; start++) {
    const pixel = queue[start];
    const x = pixel % width;
    if (x > 0) visit(pixel - 1);
    if (x < width - 1) visit(pixel + 1);
    if (pixel >= width) visit(pixel - width);
    if (pixel < seen.length - width) visit(pixel + width);
  }
  return end;
}

export function createImageEditor(controls) {
  const { preview, toolbar, cropButton, backgroundButton, pinButton, apply, applyPins, undoPin,
    cancel, reset, corner, settings, tolerance, toleranceValue, restore, removeCutout, download,
    hint, progress, onChange } = controls;
  const source = document.createElement("canvas");
  const edited = document.createElement("canvas");
  const sourceContext = source.getContext("2d", { willReadFrequently: true });
  const editedContext = edited.getContext("2d", { willReadFrequently: true });
  const display = preview.getContext("2d", { alpha: false });
  const tile = document.createElement("canvas");
  tile.width = tile.height = 24;
  const checks = tile.getContext("2d");
  checks.fillStyle = "#d6dfe0";
  checks.fillRect(0, 0, 24, 24);
  checks.fillStyle = "#a9b8b9";
  checks.fillRect(0, 0, 12, 12);
  checks.fillRect(12, 12, 12, 12);
  const checkerboard = display.createPattern(tile, "repeat");
  let crop = null;
  let background = null;
  let cutout = null;
  let region;
  let pins = [];
  let tool = "";
  let selection = null;
  let drag = null;
  let renderTimer = 0;
  let backgroundJob = null;
  let backgroundFailed = false;
  let view;

  function drawPreview() {
    const scale = Math.min(preview.width / edited.width, preview.height / edited.height);
    const x = (preview.width - edited.width * scale) / 2;
    const y = (preview.height - edited.height * scale) / 2;
    view = { x, y, scale };
    display.fillStyle = "#162528";
    display.fillRect(0, 0, preview.width, preview.height);
    display.fillStyle = checkerboard;
    display.fillRect(x, y, edited.width * scale, edited.height * scale);
    display.drawImage(edited, x, y, edited.width * scale, edited.height * scale);
    if (selection) {
      const left = x + selection.x * scale;
      const top = y + selection.y * scale;
      const width = selection.width * scale;
      const height = selection.height * scale;
      display.save();
      display.fillStyle = "rgba(0, 0, 0, .52)";
      display.beginPath();
      display.rect(x, y, edited.width * scale, edited.height * scale);
      display.rect(left, top, width, height);
      display.fill("evenodd");
      display.strokeStyle = "#fff";
      display.lineWidth = 2;
      display.setLineDash([8, 5]);
      display.strokeRect(left, top, width, height);
      display.restore();
    }
    apply.disabled = !selection || selection.width < MIN_CROP_SIDE || selection.height < MIN_CROP_SIDE;
    cropButton.disabled = Math.min(region.width, region.height) <= MIN_CROP_SIDE;
    pinButton.disabled = Math.min(crop.width, crop.height) < MIN_CROP_SIDE;
    if (tool === "pins") drawPinOverlay();
  }

  function drawPinOverlay() {
    const { x, y, scale } = view;
    const originX = x - region.x * scale;
    const originY = y - region.y * scale;
    const valid = Boolean(pinBounds(pins, crop));
    applyPins.disabled = !valid;
    undoPin.disabled = pins.length === 0;
    const counter = `${pins.length} ${pins.length === 1 ? "pin" : "pins"}`;
    const prompt = valid
      ? `${counter}. Drag any pin to adjust the outline, then choose Keep selection.`
      : `${counter}. Click or tap inside the image to outline the area with at least 3 pins.`;
    if (hint.textContent !== prompt) hint.textContent = prompt;
    if (!pins.length) return;
    display.save();
    display.beginPath();
    display.rect(x, y, region.width * scale, region.height * scale);
    display.clip();
    if (valid) {
      display.beginPath();
      display.rect(x, y, region.width * scale, region.height * scale);
      tracePins(display, pins, originX, originY, scale);
      display.closePath();
      display.fillStyle = "rgba(0, 0, 0, .52)";
      display.fill("evenodd");
    }
    display.beginPath();
    tracePins(display, pins, originX, originY, scale);
    if (valid) display.closePath();
    display.strokeStyle = "#082c2b";
    display.lineWidth = 6;
    display.stroke();
    display.strokeStyle = "#7af4df";
    display.lineWidth = 3;
    display.stroke();
    for (let i = 0; i < pins.length; i++) {
      const pin = pins[i];
      display.beginPath();
      display.arc(originX + pin.x * scale, originY + pin.y * scale, i === 0 ? 9 : 7, 0, 2 * Math.PI);
      display.fillStyle = i === 0 ? "#fff" : "#7af4df";
      display.fill();
      display.strokeStyle = "#082c2b";
      display.lineWidth = 2;
      display.stroke();
    }
    display.restore();
  }

  function drawEdited(activeCutout) {
    const { x, y, width, height } = region;
    if (activeCutout) {
      editedContext.save();
      editedContext.globalCompositeOperation = "destination-out";
      editedContext.beginPath();
      editedContext.rect(0, 0, width, height);
      tracePins(editedContext, activeCutout, -x, -y, 1);
      editedContext.closePath();
      editedContext.fill("evenodd");
      editedContext.restore();
    }
    drawPreview();
  }

  function showBackgroundProgress(message = "", error = false) {
    progress.hidden = !message;
    progress.textContent = message;
    progress.dataset.error = String(error);
    download.disabled = Boolean(tool || backgroundJob || backgroundFailed);
  }

  function cancelBackgroundJob() {
    if (!backgroundJob) return;
    const { worker, timeout, resolve } = backgroundJob;
    backgroundJob = null;
    clearTimeout(timeout);
    worker.terminate();
    resolve();
  }

  function reportBackgroundError(error) {
    backgroundFailed = true;
    console.error("[Pill editor] Background removal failed.", error);
    showBackgroundProgress("Could not remove the background. Pick a new sample or restore the background.", true);
  }

  function removeBackground(pixels, activeCutout) {
    const worker = new Worker(new URL("./background-worker.js", import.meta.url), { type: "module" });
    const toleranceNumber = Number(tolerance.value);
    const started = performance.now();
    const job = { worker };
    job.done = new Promise(resolve => { job.resolve = resolve; });
    backgroundJob = job;
    showBackgroundProgress("Removing background...");
    console.info("[Pill editor] Background removal started.", {
      width: pixels.width, height: pixels.height, tolerance: toleranceNumber,
    });

    function fail(error) {
      if (backgroundJob !== job) return;
      cancelBackgroundJob();
      reportBackgroundError(error);
    }

    job.timeout = setTimeout(() => fail(new Error("Background removal timed out after 10 seconds.")), 10000);
    worker.addEventListener("error", event => fail(event.error || new Error(event.message || "Worker failed.")));
    worker.addEventListener("messageerror", () => fail(new Error("Could not read the background mask.")));
    worker.addEventListener("message", ({ data }) => {
      if (backgroundJob !== job) return;
      cancelBackgroundJob();
      try {
        editedContext.putImageData(data.pixels, 0, 0);
        drawEdited(activeCutout);
        showBackgroundProgress();
        console.info("[Pill editor] Background removal finished.", {
          removed: data.removed, ms: Math.round(performance.now() - started),
        });
      } catch (error) {
        reportBackgroundError(error);
      }
    });
    try {
      worker.postMessage({
        pixels,
        color: background.color,
        tolerance: toleranceNumber,
        sample: { x: background.x - region.x, y: background.y - region.y },
      }, [pixels.data.buffer]);
    } catch (error) {
      fail(error);
    }
  }

  function render() {
    clearTimeout(renderTimer);
    renderTimer = 0;
    cancelBackgroundJob();
    backgroundFailed = false;
    if (!crop) return;
    const activeCutout = tool === "pins" ? null : cutout;
    region = (activeCutout && pinBounds(activeCutout, crop)) || crop;
    const { x, y, width, height } = region;
    edited.width = width;
    edited.height = height;
    editedContext.drawImage(source, x, y, width, height, 0, 0, width, height);
    const pixels = background ? editedContext.getImageData(0, 0, width, height) : null;
    drawEdited(activeCutout);
    showBackgroundProgress();
    if (pixels) {
      try {
        removeBackground(pixels, activeCutout);
      } catch (error) {
        reportBackgroundError(error);
      }
    }
  }

  function chooseTool(next = "") {
    const pinViewChanged = (tool === "pins") !== (next === "pins");
    tool = next;
    drag = null;
    selection = null;
    pins = tool === "pins" && cutout ? cutout.map(point => ({ ...point })) : [];
    console.info("[Pill editor] Tool changed.", { tool: tool || "none" });
    preview.dataset.tool = tool;
    removeCutout.hidden = !cutout;
    download.disabled = Boolean(tool || backgroundJob || backgroundFailed);
    cropButton.setAttribute("aria-pressed", String(tool === "crop"));
    backgroundButton.setAttribute("aria-pressed", String(tool === "sample"));
    pinButton.setAttribute("aria-pressed", String(tool === "pins"));
    apply.hidden = tool !== "crop";
    applyPins.hidden = tool !== "pins";
    undoPin.hidden = tool !== "pins";
    cancel.hidden = !tool;
    corner.hidden = tool !== "sample";
    settings.hidden = !background;
    hint.textContent = {
      crop: "Drag a box around the pill, then apply the crop. Arrow keys move the box. Hold Shift to resize.",
      sample: "Pick the background beside the pill, or sample the top-left corner.",
      pins: "Click or tap to place at least 3 pins. Drag a pin to refine the outline, then choose Keep selection.",
    }[tool] || (background
      ? "Adjust tolerance to keep the outline and surface details intact."
      : "Crop the image, sample a background color, or outline the area to keep.");
    if (pinViewChanged && crop) render();
    if (tool === "crop") {
      const { width, height } = region;
      const inset = side => Math.floor(Math.min(side * .1, (side - MIN_CROP_SIDE) / 2));
      const insetX = inset(width);
      const insetY = inset(height);
      selection = cropSelection({ x: insetX, y: insetY }, { x: width - insetX, y: height - insetY });
    }
    if (crop && region) drawPreview();
  }

  function sampleBackground(point) {
    const x = region.x + clamp(Math.floor(point.x), 0, region.width - 1);
    const y = region.y + clamp(Math.floor(point.y), 0, region.height - 1);
    background = { x, y, color: sourceContext.getImageData(x, y, 1, 1).data.slice(0, 3) };
    chooseTool();
    render();
    onChange();
  }

  function pointInImage(event, insideOnly = false) {
    const bounds = preview.getBoundingClientRect();
    if (!view || !region || !bounds.width || !bounds.height) return null;
    const x = ((event.clientX - bounds.left) * preview.width / bounds.width - view.x) / view.scale;
    const y = ((event.clientY - bounds.top) * preview.height / bounds.height - view.y) / view.scale;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    if (insideOnly && (x < 0 || y < 0 || x >= region.width || y >= region.height)) return null;
    return { x: clamp(x, 0, region.width), y: clamp(y, 0, region.height) };
  }

  function applyCrop() {
    if (apply.disabled || !selection) return;
    crop = { ...selection, x: region.x + selection.x, y: region.y + selection.y };
    chooseTool();
    render();
    onChange();
    console.info("[Pill editor] Crop applied.", { ...crop });
  }

  function pointOnSource(point) {
    return { x: point.x + region.x, y: point.y + region.y };
  }

  function pinAt(point) {
    return pins.findIndex(pin => Math.hypot(pin.x - point.x, pin.y - point.y) * view.scale <= 17);
  }

  function keepSelection() {
    if (applyPins.disabled) return;
    cutout = pins;
    chooseTool();
    onChange();
    console.info("[Pill editor] Cutout applied.", { pins: cutout.length, width: region.width, height: region.height });
  }

  function undoLastPin() {
    pins.pop();
    drawPreview();
  }

  preview.addEventListener("click", event => {
    if (tool !== "pins" && tool !== "sample") return;
    const target = pointInImage(event, true);
    if (!target) {
      hint.textContent = "Click inside the photo. The margins are outside the image.";
      console.warn("[Pill editor] Click outside the image.", { tool });
      return;
    }
    if (tool === "sample") {
      sampleBackground(target);
      return;
    }
    const point = pointOnSource(target);
    if (pinAt(point) >= 0) return;
    pins.push(point);
    console.info("[Pill editor] Pin added.", { pin: pins.length, x: Math.round(point.x), y: Math.round(point.y) });
    drawPreview();
  });

  preview.addEventListener("pointerdown", event => {
    if ((tool !== "crop" && tool !== "pins") || drag || event.button !== 0) return;
    const start = pointInImage(event, true);
    if (!start) return;
    if (tool === "pins") {
      const index = pinAt(pointOnSource(start));
      if (index < 0) return;
      drag = { id: event.pointerId, index, previous: pins[index] };
    } else {
      drag = { id: event.pointerId, start, previous: selection };
      selection = cropSelection(start, start);
    }
    if (event.isTrusted) preview.setPointerCapture(event.pointerId);
    drawPreview();
  });
  preview.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) return;
    const point = pointInImage(event);
    if (!point) return;
    if (tool === "pins") pins[drag.index] = pointOnSource(point);
    else selection = cropSelection(drag.start, point);
    drawPreview();
  });
  preview.addEventListener("pointerup", event => {
    if (drag?.id !== event.pointerId) return;
    if (tool === "pins") {
      const pin = pins[drag.index];
      if (pin !== drag.previous) {
        console.info("[Pill editor] Pin moved.", { pin: drag.index + 1, x: Math.round(pin.x), y: Math.round(pin.y) });
      }
    } else {
      selection = cropSelection(drag.start, pointInImage(event) || drag.start);
      if (selection.width < MIN_CROP_SIDE || selection.height < MIN_CROP_SIDE) {
        selection = drag.previous;
      }
    }
    drag = null;
    drawPreview();
  });
  preview.addEventListener("lostpointercapture", () => {
    if (!drag) return;
    if (tool === "pins") pins[drag.index] = drag.previous;
    else selection = drag.previous;
    drag = null;
    drawPreview();
  });

  preview.addEventListener("keydown", event => {
    if (!tool) return;
    if (event.key === "Escape") chooseTool();
    if (tool === "pins") {
      if (event.key === "Enter") keepSelection();
      if (event.key === "Backspace") {
        event.preventDefault();
        undoLastPin();
      }
      return;
    }
    if (tool !== "crop" || !selection) return;
    if (event.key === "Enter") applyCrop();
    const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!direction) return;
    event.preventDefault();
    const [dx, dy] = direction.map(value => value * 8);
    const { x, y, width, height } = selection;
    selection = event.shiftKey
      ? { x, y, width: clamp(width + dx, MIN_CROP_SIDE, region.width - x),
        height: clamp(height + dy, MIN_CROP_SIDE, region.height - y) }
      : { x: clamp(x + dx, 0, region.width - width), y: clamp(y + dy, 0, region.height - height),
        width, height };
    drawPreview();
  });

  function resetEdits() {
    crop = { x: 0, y: 0, width: source.width, height: source.height };
    background = null;
    cutout = null;
    tolerance.value = tolerance.defaultValue;
    toleranceValue.value = tolerance.value;
    chooseTool();
    render();
    onChange();
  }

  cropButton.addEventListener("click", () => {
    chooseTool(tool === "crop" ? "" : "crop");
    if (tool) preview.focus();
  });
  backgroundButton.addEventListener("click", () => chooseTool(tool === "sample" ? "" : "sample"));
  pinButton.addEventListener("click", () => {
    chooseTool(tool === "pins" ? "" : "pins");
    if (tool) {
      preview.focus({ preventScroll: true });
      console.info("[Pill editor] Pin cutout active.", { pins: pins.length, width: region.width, height: region.height });
    }
  });
  applyPins.addEventListener("click", keepSelection);
  undoPin.addEventListener("click", undoLastPin);
  apply.addEventListener("click", applyCrop);
  cancel.addEventListener("click", () => chooseTool());
  reset.addEventListener("click", resetEdits);
  corner.addEventListener("click", () => sampleBackground({ x: 0, y: 0 }));
  tolerance.addEventListener("input", () => {
    toleranceValue.value = tolerance.value;
    onChange();
    clearTimeout(renderTimer);
    renderTimer = setTimeout(render, 120);
  });
  restore.addEventListener("click", () => {
    background = null;
    chooseTool();
    render();
    onChange();
  });
  removeCutout.addEventListener("click", () => {
    cutout = null;
    chooseTool();
    render();
    onChange();
  });
  async function finishProcessing() {
    while (renderTimer || backgroundJob) {
      if (renderTimer) render();
      await backgroundJob?.done;
    }
    if (backgroundFailed) throw new Error("Restore or resample the background before continuing.");
  }

  download.addEventListener("click", async () => {
    try {
      console.info("[Pill editor] Preparing PNG download.");
      showBackgroundProgress("Preparing PNG download...");
      await finishProcessing();
      const blob = await new Promise(resolve => edited.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("The browser could not encode the edited image as PNG.");
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "pill-edit.png";
      link.click();
      showBackgroundProgress("PNG download started.");
      console.info("[Pill editor] PNG download started.", { bytes: blob.size });
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      console.error("[Pill editor] PNG export failed.", error);
      showBackgroundProgress(error.message, true);
    }
  });

  return {
    get hasImage() { return crop !== null; },
    get isEditing() { return Boolean(tool); },
    setImage(image, width, height) {
      const size = fitSize(width, height, MAX_IMAGE_SIDE);
      source.width = size.width;
      source.height = size.height;
      sourceContext.drawImage(image, 0, 0, source.width, source.height);
      resetEdits();
      preview.hidden = false;
      toolbar.hidden = false;
    },
    clear() {
      clearTimeout(renderTimer);
      renderTimer = 0;
      cancelBackgroundJob();
      backgroundFailed = false;
      crop = null;
      background = null;
      cutout = null;
      region = null;
      chooseTool();
      showBackgroundProgress();
      preview.hidden = true;
      toolbar.hidden = true;
    },
    async toBlob() {
      await finishProcessing();
      const modelInput = document.createElement("canvas");
      modelInput.width = edited.width;
      modelInput.height = edited.height;
      const context = modelInput.getContext("2d", { alpha: false });
      context.fillStyle = MATTE;
      context.fillRect(0, 0, modelInput.width, modelInput.height);
      context.drawImage(edited, 0, 0);
      return new Promise(resolve => modelInput.toBlob(resolve, "image/png"));
    },
  };
}
