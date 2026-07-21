
d = {}

c = 0
n = 6
for i in range(n):
    for j in range(i,n):
        d[(i,j)] = c
        c += 1

for i in range(n):
    for j in range(i,n):
        itype1 = i 
        itype2 = j 
        idx = itype1 * n - itype1 * (itype1 - 1) // 2 + (itype2 - itype1)
        print(f"{itype1},{itype2} -> {idx}, {d[(itype1,itype2)]}")