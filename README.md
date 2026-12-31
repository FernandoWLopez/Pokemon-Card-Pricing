# Vault intro: 3D source

Source for the opening animation on the site. **Don't merge this branch into `main`**: the 3D models would push the repo over its 25 MB limit. The finished videos and player are on `opus/vault-intro`.

- `app/index.html`: live preview with the hat, hair and scene options. Serve it over HTTP: `cd app && python -m http.server`.
- `app/intro3d.js`: scene, throw, coat, hats, ball and camera.
- `app/render.html`: the version chosen for the site (Vault scene, fedora, white hair).
- `app/cast/*.glb`: Corin, for the golden hour and Vault scenes.
- `render.py`: renders every frame. Needs Python Playwright with Chromium.

## Rebuild the site videos

```bash
python render.py wide 1600 900
python render.py tall 720 1560
ffmpeg -framerate 60 -i /tmp/fr-wide/%04d.png -c:v libx264 -preset veryslow -crf 27 -profile:v high -pix_fmt yuv420p -movflags +faststart -an intro-wide.mp4
```

Do the same for `tall`, then copy both into `docs/assets/`. If the throw timing changes, update `HIT` in `docs/js/intro.js`.

## Credits

Corin is restyled from the VRoid sample model "Sakurada Fumiriya" (marked CC0 in the file's own metadata). The coat, hats, ball and scenery are original. Libraries: three.js and @pixiv/three-vrm (both MIT).
