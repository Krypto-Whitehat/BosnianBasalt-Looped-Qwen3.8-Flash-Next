import re
src = open("quicktest.py", encoding="utf-8").read()
src = src.replace("t2-looped.json", "t1pass-looped.json")
open("quicktest-p1x.py", "w", encoding="utf-8").write(src)
print("written")
