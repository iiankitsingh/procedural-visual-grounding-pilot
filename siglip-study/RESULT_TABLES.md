## Complete pointing and rank results

| Condition | Method | Hits / N | Hit rate (Wilson 95%) | Mean norm. error | Target-cell accuracy | Correct cell given proposal recall | Hit given correct cell |
|---|---|---:|---:|---:|---:|---:|---:|
| overall | SigLIP joint | 102/120 | 85.0% (77.5%–90.3%) | 0.0410 | 90.0% | 90.3% | 94.4% |
| overall | Classical matched | 95/120 | 79.2% (71.1%–85.5%) | 0.0880 | 79.2% | 84.1% | 100.0% |
| overall | SigLIP color query | 47/120 | 39.2% (30.9%–48.1%) | 0.2190 | 41.7% | 41.6% | 94.0% |
| overall | SigLIP shape query | 29/120 | 24.2% (17.4%–32.6%) | 0.2854 | 25.8% | 25.7% | 93.5% |
| overall | Image-only rank | 7/120 | 5.8% (2.9%–11.6%) | 0.3564 | 5.8% | 6.2% | 100.0% |
| overall | Text-only rank | 14/120 | 11.7% (7.1%–18.6%) | 0.3244 | 13.3% | 12.4% | 87.5% |
| overall | Blind center | 12/120 | 10.0% (5.8%–16.7%) | 0.2573 | — | — | — |
| clean sparse | SigLIP joint | 24/24 | 100.0% (86.2%–100.0%) | 0.0000 | 100.0% | 100.0% | 100.0% |
| clean sparse | Classical matched | 24/24 | 100.0% (86.2%–100.0%) | 0.0000 | 100.0% | 100.0% | 100.0% |
| clean sparse | SigLIP color query | 15/24 | 62.5% (42.7%–78.8%) | 0.1210 | 62.5% | 62.5% | 100.0% |
| clean sparse | SigLIP shape query | 12/24 | 50.0% (31.4%–68.6%) | 0.1546 | 50.0% | 50.0% | 100.0% |
| clean sparse | Image-only rank | 2/24 | 8.3% (2.3%–25.8%) | 0.3325 | 8.3% | 8.3% | 100.0% |
| clean sparse | Text-only rank | 1/24 | 4.2% (0.7%–20.2%) | 0.3454 | 4.2% | 4.2% | 100.0% |
| clean sparse | Blind center | 3/24 | 12.5% (4.3%–31.0%) | 0.2469 | — | — | — |
| clean clutter | SigLIP joint | 24/24 | 100.0% (86.2%–100.0%) | 0.0000 | 100.0% | 100.0% | 100.0% |
| clean clutter | Classical matched | 24/24 | 100.0% (86.2%–100.0%) | 0.0000 | 100.0% | 100.0% | 100.0% |
| clean clutter | SigLIP color query | 11/24 | 45.8% (27.9%–64.9%) | 0.1887 | 45.8% | 45.8% | 100.0% |
| clean clutter | SigLIP shape query | 9/24 | 37.5% (21.2%–57.3%) | 0.2552 | 37.5% | 37.5% | 100.0% |
| clean clutter | Image-only rank | 4/24 | 16.7% (6.7%–35.9%) | 0.2959 | 16.7% | 16.7% | 100.0% |
| clean clutter | Text-only rank | 2/24 | 8.3% (2.3%–25.8%) | 0.3539 | 8.3% | 8.3% | 100.0% |
| clean clutter | Blind center | 2/24 | 8.3% (2.3%–25.8%) | 0.2525 | — | — | — |
| shifted clutter | SigLIP joint | 21/24 | 87.5% (69.0%–95.7%) | 0.0074 | 100.0% | 100.0% | 87.5% |
| shifted clutter | Classical matched | 14/24 | 58.3% (38.8%–75.5%) | 0.1800 | 58.3% | 66.7% | 100.0% |
| shifted clutter | SigLIP color query | 6/24 | 25.0% (12.0%–44.9%) | 0.2733 | 33.3% | 28.6% | 75.0% |
| shifted clutter | SigLIP shape query | 7/24 | 29.2% (14.9%–49.2%) | 0.2446 | 33.3% | 33.3% | 87.5% |
| shifted clutter | Image-only rank | 1/24 | 4.2% (0.7%–20.2%) | 0.4048 | 4.2% | 4.8% | 100.0% |
| shifted clutter | Text-only rank | 2/24 | 8.3% (2.3%–25.8%) | 0.3466 | 8.3% | 9.5% | 100.0% |
| shifted clutter | Blind center | 3/24 | 12.5% (4.3%–31.0%) | 0.2662 | — | — | — |
| occluded clutter | SigLIP joint | 20/24 | 83.3% (64.1%–93.3%) | 0.0578 | 83.3% | 83.3% | 100.0% |
| occluded clutter | Classical matched | 23/24 | 95.8% (79.8%–99.3%) | 0.0107 | 95.8% | 95.8% | 100.0% |
| occluded clutter | SigLIP color query | 8/24 | 33.3% (18.0%–53.3%) | 0.2473 | 33.3% | 33.3% | 100.0% |
| occluded clutter | SigLIP shape query | 0/24 | 0.0% (0.0%–13.8%) | 0.3828 | 0.0% | 0.0% | — |
| occluded clutter | Image-only rank | 0/24 | 0.0% (0.0%–13.8%) | 0.3874 | 0.0% | 0.0% | — |
| occluded clutter | Text-only rank | 4/24 | 16.7% (6.7%–35.9%) | 0.3322 | 16.7% | 16.7% | 100.0% |
| occluded clutter | Blind center | 1/24 | 4.2% (0.7%–20.2%) | 0.2873 | — | — | — |
| shifted occluded clutter | SigLIP joint | 13/24 | 54.2% (35.1%–72.1%) | 0.1399 | 66.7% | 65.0% | 81.2% |
| shifted occluded clutter | Classical matched | 10/24 | 41.7% (24.5%–61.2%) | 0.2493 | 41.7% | 50.0% | 100.0% |
| shifted occluded clutter | SigLIP color query | 7/24 | 29.2% (14.9%–49.2%) | 0.2647 | 33.3% | 35.0% | 87.5% |
| shifted occluded clutter | SigLIP shape query | 1/24 | 4.2% (0.7%–20.2%) | 0.3900 | 8.3% | 5.0% | 50.0% |
| shifted occluded clutter | Image-only rank | 0/24 | 0.0% (0.0%–13.8%) | 0.3617 | 0.0% | 0.0% | — |
| shifted occluded clutter | Text-only rank | 5/24 | 20.8% (9.2%–40.5%) | 0.2440 | 29.2% | 25.0% | 71.4% |
| shifted occluded clutter | Blind center | 3/24 | 12.5% (4.3%–31.0%) | 0.2338 | — | — | — |

## Binding diagnostics

Each row counts selected cells. A correct object cell may still miss its visible pixels; an empty cell has no annotated object center. Blind center is excluded.

| Condition | Method | Correct | Color correct only | Shape correct only | Neither | Empty |
|---|---|---:|---:|---:|---:|---:|
| overall | SigLIP joint | 108 | 2 | 10 | 0 | 0 |
| overall | Classical matched | 95 | 17 | 2 | 4 | 2 |
| overall | SigLIP color query | 50 | 67 | 1 | 2 | 0 |
| overall | SigLIP shape query | 31 | 0 | 89 | 0 | 0 |
| overall | Image-only rank | 7 | 27 | 38 | 45 | 3 |
| overall | Text-only rank | 16 | 16 | 23 | 45 | 20 |
| clean sparse | SigLIP joint | 24 | 0 | 0 | 0 | 0 |
| clean sparse | Classical matched | 24 | 0 | 0 | 0 | 0 |
| clean sparse | SigLIP color query | 15 | 9 | 0 | 0 | 0 |
| clean sparse | SigLIP shape query | 12 | 0 | 12 | 0 | 0 |
| clean sparse | Image-only rank | 2 | 7 | 9 | 6 | 0 |
| clean sparse | Text-only rank | 1 | 4 | 5 | 2 | 12 |
| clean clutter | SigLIP joint | 24 | 0 | 0 | 0 | 0 |
| clean clutter | Classical matched | 24 | 0 | 0 | 0 | 0 |
| clean clutter | SigLIP color query | 11 | 13 | 0 | 0 | 0 |
| clean clutter | SigLIP shape query | 9 | 0 | 15 | 0 | 0 |
| clean clutter | Image-only rank | 4 | 5 | 4 | 11 | 0 |
| clean clutter | Text-only rank | 2 | 3 | 4 | 11 | 4 |
| shifted clutter | SigLIP joint | 24 | 0 | 0 | 0 | 0 |
| shifted clutter | Classical matched | 14 | 7 | 0 | 2 | 1 |
| shifted clutter | SigLIP color query | 8 | 16 | 0 | 0 | 0 |
| shifted clutter | SigLIP shape query | 8 | 0 | 16 | 0 | 0 |
| shifted clutter | Image-only rank | 1 | 6 | 8 | 8 | 1 |
| shifted clutter | Text-only rank | 2 | 3 | 5 | 12 | 2 |
| occluded clutter | SigLIP joint | 20 | 1 | 3 | 0 | 0 |
| occluded clutter | Classical matched | 23 | 1 | 0 | 0 | 0 |
| occluded clutter | SigLIP color query | 8 | 14 | 0 | 2 | 0 |
| occluded clutter | SigLIP shape query | 0 | 0 | 24 | 0 | 0 |
| occluded clutter | Image-only rank | 0 | 6 | 9 | 9 | 0 |
| occluded clutter | Text-only rank | 4 | 3 | 6 | 10 | 1 |
| shifted occluded clutter | SigLIP joint | 16 | 1 | 7 | 0 | 0 |
| shifted occluded clutter | Classical matched | 10 | 9 | 2 | 2 | 1 |
| shifted occluded clutter | SigLIP color query | 8 | 15 | 1 | 0 | 0 |
| shifted occluded clutter | SigLIP shape query | 2 | 0 | 22 | 0 | 0 |
| shifted occluded clutter | Image-only rank | 0 | 3 | 8 | 11 | 2 |
| shifted occluded clutter | Text-only rank | 7 | 3 | 3 | 10 | 1 |

## Shared proposal recall

| Condition | Any candidate point on visible target | Target-cell candidate point on visible target |
|---|---:|---:|
| overall | 113/120 | 113/120 |
| clean sparse | 24/24 | 24/24 |
| clean clutter | 24/24 | 24/24 |
| shifted clutter | 21/24 | 21/24 |
| occluded clutter | 24/24 | 24/24 |
| shifted occluded clutter | 20/24 | 20/24 |
