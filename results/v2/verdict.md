# v2 verdict (written by 12_activity_v2.py straight after the primary tests)

| Test | Estimate (pm) | 95% interval (pm) | raw p | Holm p | placebo rate | positive |
|---|---|---|---|---|---|---|
| H7 | +1.92 | [+1.78, +2.06] | 0.0000 | 0.0000 | 0.05 | yes |
| H8 | -0.25 | [-0.66, +0.16] | 0.2347 | 0.2347 | 0.01 | no |
| H9 | +0.76 | [+0.55, +0.97] | 0.0000 | 0.0000 | 0.04 | yes |

Conditions:
- H7: interval excludes 0 and Holm p<0.05: yes (Holm p 0.0000); placebo <= 10%: yes; [M/H] same sign, excludes 0: yes
- H8: interval excludes 0 and Holm p<0.05: no (Holm p 0.2347); placebo <= 10%: yes; [M/H] same sign, excludes 0: no
- H9: interval excludes 0 and Holm p<0.05: yes (Holm p 0.0000); placebo <= 10%: yes; [M/H] same sign, excludes 0: yes

Delta_w(S-sub) +0.87 pm, Delta_w(S-dark) +1.12 pm, Delta(S-sub, all matched) +0.84 [+0.46, +1.22] pm

Reading (plan Sect. 6):
- R1: H7 is positive but not in the pattern the plan's outcome table names; see the numbers.
- R2: inconclusive.
- H8 could see differences of about 0.58 pm with 80% power.
