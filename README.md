# Vault intro: 3D source

Source for the opening animation on the site. **Don't merge this branch into `main`**: the 3D models would push the repo over its 25 MB limit. The finished videos and player are on `main`.

- `app/index.html`: live preview with the hat, hair and scene options. Serve it over HTTP: `cd app && python -m http.server`.
- `app/intro3d.js`: scene, throw, coat, hats, ball and camera.
- `app/render.html`: the version chosen for the site (golden hour, fedora, white hair).
- `app/cast/*.glb`: Corin, for the golden hour and Vault scenes.
- `plate.py`: renders the landscape without Corin, used as the app background (`docs/assets/scene-*.webp`).
- `render.py`: renders every frame. Needs Python Playwright with Chromium.

## Rebuild the site videos

```bash
python render.py wide 2400 1350
python render.py tall 1080 2340
ffmpeg -framerate 60 -i /tmp/fr-wide/%04d.png -vf "scale=1600:900:flags=lanczos,unsharp=3:3:0.3:3:3:0,format=yuv420p,addroi=x=600:y=110:w=440:h=780:qoffset=-0.17" -c:v libx264 -preset veryslow -crf 34 -aq-mode 3 -tune animation -profile:v high -level 4.2 -refs 4 -movflags +faststart -an intro-wide.mp4
```

For `tall`, use `scale=864:1872`, `addroi=x=170:y=560:w=560:h=1100:qoffset=-0.15` and `-crf 36`. Copy both into `docs/assets/`, then raise the video `?v=` numbers in `docs/js/intro.js`. If the throw timing changes, update `HIT` there too.

## Credits

Corin is restyled from the VRoid sample model "Sakurada Fumiriya" (marked CC0 in the file's own metadata). The coat, hats, ball and scenery are original. Libraries: three.js and @pixiv/three-vrm (both MIT).
