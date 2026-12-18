/* Keep the last decoded frame visible while the next JPEG is being decoded. */
(function (root) {
  "use strict";

  function createPreviewPlayer(canvas, ImageType) {
    const context = canvas.getContext("2d", { alpha: false });
    let stream = null;
    let epoch = 0;
    let newestSequence = -1;
    let paintedSequence = -1;
    let pending = null;
    let decoding = false;

    function clear() {
      context.fillStyle = "#101417";
      context.fillRect(0, 0, canvas.width, canvas.height);
    }

    function drain() {
      if (decoding || pending === null) return;
      const frame = pending;
      pending = null;
      decoding = true;
      const image = new ImageType();
      function finish() {
        decoding = false;
        image.onload = image.onerror = null;
        drain();
      }
      image.onload = function () {
        if (frame.epoch === epoch && frame.sequence > paintedSequence) {
          // drawImage replaces the pixels in one operation. Never clear a valid
          // frame while waiting for its replacement, and never paint old jobs.
          context.drawImage(image, 0, 0, canvas.width, canvas.height);
          paintedSequence = frame.sequence;
        }
        finish();
      };
      image.onerror = finish; // A bad frame must not blank or freeze the player.
      image.src = "data:image/jpeg;base64," + frame.jpeg;
    }

    clear();
    return {
      render: function (args) {
        if (args.stream_id !== stream) {
          stream = args.stream_id;
          epoch += 1;
          newestSequence = paintedSequence = -1;
          pending = null;
          clear();
        }
        if (typeof args.jpeg !== "string" || !Number.isInteger(args.sequence) ||
            args.sequence <= newestSequence) return;
        newestSequence = args.sequence;
        pending = { jpeg: args.jpeg, sequence: args.sequence, epoch: epoch };
        drain();
      }
    };
  }

  if (typeof module === "object" && module.exports) {
    module.exports = { createPreviewPlayer: createPreviewPlayer };
  } else {
    root.TrafficPreview = { createPreviewPlayer: createPreviewPlayer };
  }
})(typeof window !== "undefined" ? window : globalThis);
