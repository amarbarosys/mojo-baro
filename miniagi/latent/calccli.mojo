"""calc CLI: evaluate one arithmetic expression (the bench's calc tool). Prints the value (GSM8K style) or "error"; exit 1 on error."""
from std.sys import argv, exit
from calc import calc, fmt


def main():
    var a = argv()
    var c = calc(String(a[1]) if len(a) > 1 else String(""))
    if c[0]:
        print(fmt(c[1]))
    else:
        print("error")
        exit(1)
