from pathlib import Path
import sys
ui=Path(sys.argv[1])
s=ui.read_text('utf-8')
assert s.count('    root._ui_images = []')==1
s=s.replace('    root._ui_images = []','''    root._ui_images = []
    import os
    if os.environ.get("UI04_TEST_EXE") == "1":
        _ui04_probe(root)''')
ui.write_text(s+'\n\n'+Path('tests/ui_probe.py').read_text('utf-8'),encoding='utf-8')

# Prepare the disposable test sources only for explicitly marked comparisons.
# The same portable build, entry point and extraction checks apply to both.
import subprocess
import shutil
subject = subprocess.check_output(['git', 'log', '-1', '--format=%s'], text=True)
if '[dpi-ttk]' in subject or '[dpi-ctk]' in subject:
    shutil.copyfile('tests/dpi_preview.py', ui.with_name('dpi_preview.py'))
    app = ui.with_name('app.py')
    code = app.read_text('utf-8')
    def replace_once(old, new):
        global code
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    replace_once('import ui_standard as ui', 'import ui_standard as ui\nimport dpi_preview')
    replace_once('        tk_root = tk.Tk()', '        dpi_preview.enable_dpi()\n        tk_root = tk.Tk()')
    replace_once('        self.root = root\n        ui.install', '        self.root = root\n        dpi_preview.sync_dpi(root)\n        ui.install')
    replace_once('        self.build()','        dpi_preview.scale_theme(self, style)\n        self.build()\n        dpi_preview.fit_choices(self)')
    if '[dpi-ctk]' in subject:
        import ctk_checks
        ctk_checks.prepare()
        for module in ('ui_ctk.py', 'ctk_preview.py'):
            shutil.copyfile(Path('tests') / module, ui.with_name(module))
        replace_once('import dpi_preview', 'import dpi_preview\nimport ctk_preview')
        replace_once('dpi_preview.fit_choices(self)', 'ctk_preview.fit_choices(self)')
        start = code.index('    def build(self):')
        end = code.index('    def change_language', start)
        body = code[start:end]
        assert body.count('ttk.Button(') == 8 and body.count('ttk.Combobox(') == 7
        body = body.replace('ttk.Button(', 'ctk_preview.Button(')
        body = body.replace('ttk.Combobox(', 'ctk_preview.Choice(')
        code = code[:start] + body + code[end:]
        language = ui.with_name('language.py')
        labels = language.read_text('utf-8')
        original = 'widget.__class__.__name__ == "CTkCheckBox"'
        assert labels.count(original) == 1
        labels = labels.replace(original, 'widget.__class__.__name__ in ("CTkCheckBox", "Button")')
        language.write_text(labels, encoding='utf-8')
    app.write_text(code, encoding='utf-8')
