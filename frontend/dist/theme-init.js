// External rather than inline: CSP script-src 'self' blocks inline scripts.
// This synchronously applies the theme before React renders, preventing flash.
(function () {
  var theme = 'dark';
  try {
    var saved = localStorage.getItem('sfedu_theme');
    if (saved === 'dark' || saved === 'light') theme = saved;
  } catch (e) {
    // Browser may block localStorage; default to dark theme.
  }
  document.documentElement.setAttribute('data-theme', theme);
})();
