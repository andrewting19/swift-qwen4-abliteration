
import subprocess
from pathlib import Path
from PIL import Image
CH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
base = Path("release/assets").resolve()
for name in ["scorecard", "refusals", "capability"]:
    png = base / (name + ".png")
    subprocess.run([CH, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
        "--virtual-time-budget=6000", "--window-size=920,1400", "--screenshot=" + str(png),
        "file://" + str(base / "html" / (name + ".html"))], check=True, capture_output=True)
    im = Image.open(png).convert("RGB"); w, h = im.size; px = im.load()
    last = h - 1
    while last > 0 and all(sum(px[x, last]) > 760 for x in range(0, w, 5)):
        last -= 1
    im = im.crop((0, 0, w, min(h, last + 56))); im.save(png, optimize=True)
    print(name, im.size)

