"""Find the three actual column rectangles in the extracted application's pixels."""
import ctypes as c
from ctypes import wintypes as W
import time
from PIL import ImageChops, ImageGrab
from ui_display import u
from ui_review import box
from ui_actions import require


def verify(h, out, case):
    original = W.RECT()
    require(u.GetWindowRect(h,c.byref(original)), 'window rectangle unavailable')
    results = {}
    try:
        for size in ('normal','minimum'):
            if size == 'minimum':
                require(u.SetWindowPos(h,0,40,40,100,100,0x14),'minimum window size')
                time.sleep(.5)
            rect = box(h)
            x,y,right,bottom = rect
            def grab():
                return ImageGrab.grab(bbox=tuple(rect)).convert('RGB')
            u.SetCursorPos(4,4)
            time.sleep(.3)
            base = grab()
            width,height = base.size
            name = case+'-'+size
            base.save(out/(name+'.png'))
            border = (51,51,51)
            lines = [i for i in range(int(.34*height),int(.85*height))
                     if list(base.crop((0,i,width,i+1)).get_flattened_data()).count(border) > width*.9]
            pairs = [(a,b) for a,b in zip(lines,lines[1:]) if 13<b-a<50 and a-1 in lines and b+1 in lines]
            require(len(pairs)==1, f'{name} heading band {pairs}')
            top,end = pairs[0]
            dividers = [j for j in range(width)
                        if all(base.getpixel((j,i))==border for i in range(top,end))]
            require(len(dividers)==8 and all(b==a+1 for a,b in zip(dividers[::2],dividers[1::2])),
                    f'{name} unexpected border or separator {dividers}')
            band = (0,top-1,width,end+2)
            reference = base.crop(band)
            cells = []
            for left,r in zip(dividers[1::2],dividers[2::2]):
                cell = base.crop((left+1,top+1,r,end))
                gold = list(cell.get_flattened_data()).count((198,169,94))
                require(gold>5, f'{name} heading {left} missing light gold text')
                require(u.GetForegroundWindow()==h, 'foreground lost before hover')
                u.SetCursorPos(x+(left+r)//2,y+(top+end)//2)
                time.sleep(.3)
                current = grab().crop(band)
                delta = ImageChops.difference(reference,current).getbbox()
                if delta:
                    current.save(out/f'{name}-hover-{left}.png')
                require(not delta, f'{name} changed heading {left} {delta}')
                cells.append([left,r,gold])
            require(len(cells)==3 and box(h)==rect and not u.IsHungAppWindow(h),name)
            results[size]=dict(rect=rect,cells=cells)
            print('HEADINGS',name,results[size],flush=True)
    finally:
        u.SetCursorPos(4,4)
        u.SetWindowPos(h,0,original.left,original.top,original.right-original.left,
                       original.bottom-original.top,0x14)
        time.sleep(.5)
    return results
