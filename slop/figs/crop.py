import sys
from PIL import Image, ImageChops
src, dst = sys.argv[1:3]
im = Image.open(src).convert("RGB")
bg = Image.new("RGB", im.size, (255, 255, 255))
box = ImageChops.difference(im, bg).getbbox()
pad = 40
im = im.crop((max(box[0]-pad,0), max(box[1]-pad,0), min(box[2]+pad, im.width), min(box[3]+pad, im.height)))
im.save(dst)
print(dst, im.size)
