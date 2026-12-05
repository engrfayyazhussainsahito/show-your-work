import json, base64, glob, os
R = os.environ.get('NC_ROOT', '.') + '/'
LIGHT = ("--bg:#EDF0F5;--panel:#FFFFFF;--panel-2:#F2F5F9;--line:#DAE0E9;--line-2:#C2CBD8;--fg:#0B1220;--fg-2:#4A586D;--fg-3:#7A869A;"
"--accent:#E0540A;--accent-2:#F08A3C;--on-accent:#FFFFFF;--cool:#1F6FE5;--good:#0C7A4C;--warn:#946200;--bad:#C62828;"
"--shadow:0 1px 2px rgba(15,25,45,.06),0 18px 40px -26px rgba(15,25,45,.28);color-scheme:light")
def font(fam, pkg, wght):
    f = R + 'fonts/%s-latin-wght-normal.woff2' % pkg
    return "@font-face{font-family:'%s';font-style:normal;font-display:swap;font-weight:%s;src:url(data:font/woff2;base64,%s) format('woff2')}" % (fam, wght, base64.b64encode(open(f, 'rb').read()).decode())
FONTS = font('Geist', 'geist', '100 900') + font('Geist Mono', 'geist-mono', '100 900') + font('Bricolage Grotesque', 'bricolage-grotesque', '200 800')
d = json.load(open(R + 'out/payload.json')); d.pop('ref', None)
n = json.load(open(R + 'out/net.json')); n.pop('ref', None)
t = open(R + 'src/template.html').read().replace('/*LIGHT*/', LIGHT).replace('/*__FONTS__*/', FONTS)
t = t.replace('/*__PAYLOAD__*/', 'const PAYLOAD=' + json.dumps(d, separators=(',', ':')) + ';\nconst NETDATA=' + json.dumps(n, separators=(',', ':')) + ';')
for k, f in [('CORE', 'core.js'), ('APP', 'app.js'), ('NET', 'net.js')]: t = t.replace('/*__%s__*/' % k, open(R + 'src/' + f).read())
open(R + 'index.html', 'w').write(t); print(len(t))
