/* Boot: draw the study views, wire the tools, find the live server, then load the default sample. */
{
  const App = window.App;
  async function boot() {
    App.safe('the study views', () => App.studyViews.init());
    App.safe('the tools', () => App.tools.init());
    document.querySelectorAll('.steps pre').forEach(pre => {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'copy'; button.textContent = 'Copy';
      button.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(pre.querySelector('code').textContent.trim());
          button.textContent = 'Copied';
        } catch (error) {
          button.textContent = 'Select to copy';
        }
        setTimeout(() => { button.textContent = 'Copy'; }, 1600);
      });
      pre.append(button);
    });
    await App.api.check();
    App.run(App.tools.defaultSample());
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
}
