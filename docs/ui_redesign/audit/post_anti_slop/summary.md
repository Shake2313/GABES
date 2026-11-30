# UI audit `post_anti_slop`

- commit `ce244b3` · 2026-12-01 03:42:32 +0900 · spawned
- initial transfer 1605 KB, 45 requests
- viewports: desktop 1440×900, phone 390×844

| metric | sas | lambda | rydberg_eit | magneto | fwm | psr |
|---|---|---|---|---|---|---|
| sidebar close/reopen (desktop) | N/A | N/A | N/A | N/A | True | N/A |
| sidebar open/close (phone) | N/A | N/A | N/A | N/A | True | N/A |
| plot top (desktop, px) | 376 | 602 | 623 | 633 | 479 | 560 |
| plot fully on 1st screen | True | True | False | True | False | True |
| rail height (px) | — | — | — | — | 1275 | — |
| rail content height | — | — | — | — | 1179 | — |
| rail height, advanced open | — | — | — | — | 1567 | — |
| rail px / main control | — | — | — | — | 71 | — |
| help glyphs | 42 | 32 | 68 | 32 | 18 | 22 |
| help ? icons | 0 | 0 | 0 | 0 | 0 | 0 |
| iframes | 0 | 0 | 0 | 0 | 0 | 0 |
| main expanders | 1 | 1 | 1 | 1 | 0 | 1 |
| text leaves, 1st screen | 29 | 27 | 31 | 30 | 41 | 32 |
| plot top (phone, px) | 536 | 861 | 906 | 1078 | 633 | 893 |
| ready after switch (ms) | 7387 | 3117 | 3121 | 13083 | 4565 | 6664 |
