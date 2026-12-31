import sys,base64,http.server,threading,functools,json
from playwright.sync_api import sync_playwright
from urllib.parse import quote
class Q(http.server.SimpleHTTPRequestHandler):
    def log_message(s,*a):pass
sv=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Q,directory='app3'));threading.Thread(target=sv.serve_forever,daemon=True).start()
J=[('wide',2700,1688,dict(fov=30,pos=[1.5,1.35,7],at=[.3,1.75,0])),('low',2700,1688,dict(fov=34,pos=[-1.0,.75,6],at=[-.2,1.75,-3])),('tall',1170,2535,dict(fov=44,pos=[1.7,1.25,7],at=[1.4,1.95,0]))]
with sync_playwright() as p:
    b=p.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
    for n,w,h,pl in J:
        pg=b.new_page(viewport={'width':w,'height':h});pg.set_default_timeout(200000);pg.on('pageerror',lambda e:print('ERR',e))
        pg.goto(f'http://127.0.0.1:{sv.server_address[1]}/plate.html?s=clean&w={w}&h={h}&pl='+quote(json.dumps(pl)));pg.wait_for_function('window.ok');open(f'/tmp/plate3-{n}.png','wb').write(base64.b64decode(pg.evaluate('frame(0.02)')));pg.close()
