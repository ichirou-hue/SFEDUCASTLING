// OAuth status posted to the originating GigaChess window.  The server puts
// base64-encoded JSON in a data attribute; no executable inline JS is required.
(function () {
  var node = document.getElementById('gigachess-oauth-result');
  if (!node) return;
  try {
    var binary = atob(node.dataset.payload || '');
    var bytes = Uint8Array.from(binary, function (char) { return char.charCodeAt(0); });
    var message = JSON.parse(new TextDecoder('utf-8').decode(bytes));
    var origin = node.dataset.targetOrigin;
    if (origin && window.opener && !window.opener.closed) {
      window.opener.postMessage(message, origin);
      window.close();
    }
  } catch (e) {
    // Keep the server-provided explanatory text visible on error.
  }
})();
