// A plain script in the head, so that the page never shows in the wrong theme first.
(() => {
  const root = document.documentElement;
  const system = matchMedia('(prefers-color-scheme: dark)');
  const read = () => {
    try {
      return localStorage.getItem('theme');
    } catch {
      return null; // Storage can be blocked. The system theme is used then.
    }
  };
  const apply = () => (root.dataset.theme = read() ?? (system.matches ? 'dark' : 'light'));
  apply();

  addEventListener('DOMContentLoaded', () => {
    const button = document.querySelector('#theme');
    const label = () => (button.textContent = root.dataset.theme === 'dark' ? 'Light theme' : 'Dark theme');
    label();
    button.addEventListener('click', () => {
      root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      try {
        localStorage.setItem('theme', root.dataset.theme);
      } catch {
        // The choice lasts for this page only.
      }
      label();
    });
    system.addEventListener('change', () => {
      apply();
      label();
    });
  });
})();
