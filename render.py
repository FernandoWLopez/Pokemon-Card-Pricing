import sys,base64,os,http.server,threading,functools,shutil
from playwright.sync_api import sync_playwright
name,w,h=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);only=[float(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else None
class Q(http.server.SimpleHTTPRequestHandler):
    def log_message(s,*a):pass
sv=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Q,directory='app'));threading.Thread(target=sv.serve_forever,daemon=True).start()
d=f'/tmp/fr-{name}';shutil.rmtree(d,ignore_errors=True);os.makedirs(d)
with sync_playwright() as p:
    b=p.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']);pg=b.new_page(viewport={'width':w,'height':h});pg.set_default_timeout(200000)
    pg.on('pageerror',lambda e:print('ERR',e));pg.goto(f'http://127.0.0.1:{sv.server_address[1]}/render.html?s=clean&w={w}&h={h}');pg.wait_for_function('window.ok');m=pg.evaluate('meta');print(m)
    ts=only or [i/60 for i in range(int((m['hit']+.02)*60)+1)]
    for i,t in enumerate(ts):open(f'{d}/{i:04d}.png','wb').write(base64.b64decode(pg.evaluate('t=>frame(t)',t)))
    print(len(ts))
