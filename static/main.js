const toggle = document.getElementById('theme-toggle');
if (toggle) {
    toggle.addEventListener('click', () => {
        const currentTheme = document.documentElement.dataset.theme;
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        document.documentElement.dataset.theme = newTheme;
        localStorage.setItem('theme', newTheme);
    });
}

const shareBtn = document.getElementById('share-btn');
if (shareBtn) {
    shareBtn.addEventListener('click', () => {
        navigator.clipboard.writeText(window.location.href).then(() => {
            const shareText = document.getElementById('share-text');
            shareText.classList.add('show');
            setTimeout(() => {
                shareText.classList.remove('show');
            }, 2000);
        });
    });
}

document.querySelectorAll('.copy-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const wrapper = btn.closest('.code-block-wrapper');
        if (wrapper) {
            const code = wrapper.querySelector('pre');
            if (code) {
                navigator.clipboard.writeText(code.textContent).then(() => {
                    btn.classList.add('copied');
                    setTimeout(() => {
                        btn.classList.remove('copied');
                    }, 2000);
                });
            }
        }
    });
});
