(() => {
  'use strict';
  const theme = document.getElementById('theme');
  const themeKey = 'sne.videoReport.theme';
  const darkMode = matchMedia('(prefers-color-scheme: dark)');
  function applyTheme() {
    document.documentElement.dataset.theme = theme.value === 'system'
      ? (darkMode.matches ? 'dark' : 'light') : theme.value;
  }
  function restoreTheme(choice) {
    theme.value = choice === 'light' || choice === 'dark' ? choice : 'system';
    applyTheme();
  }
  try { restoreTheme(localStorage.getItem(themeKey)); }
  catch { restoreTheme('system'); }
  darkMode.addEventListener('change', applyTheme);
  theme.addEventListener('change', () => {
    applyTheme();
    try {
      if (theme.value === 'system') localStorage.removeItem(themeKey);
      else localStorage.setItem(themeKey, theme.value);
    } catch { /* Some browsers disable storage for local files. */ }
  });
  window.addEventListener('storage', event => {
    if (event.key === themeKey || event.key === null) restoreTheme(event.newValue);
  });
})();
