import { replaceBackground } from "./image-editor.js";

self.addEventListener("message", ({ data: request }) => {
  const { pixels, color, tolerance, sample } = request;
  const removed = replaceBackground(pixels, color, tolerance, sample, true);
  self.postMessage({ pixels, removed }, [pixels.data.buffer]);
});
