# Storage Reclaim — 2026-12-19

Plan: `docs/plans/2026-12-19-backend-extraction-optimization.md` (Phase 0)

## Before

| metric | value |
|--------|-------|
| `service_work` total | 489.8 MiB (513,557,459 bytes) |
| files | 1,739 |
| PDFs | 49 (3 unique, 46 duplicates) |
| PDF bytes stored | 228.2 MiB |
| PDF bytes unique | 17.0 MiB |
| PDF reclaimable | 211.3 MiB |
| images | 1,268 (102 unique, 1,166 duplicates) |
| image bytes stored | 241.2 MiB |
| image bytes unique | 19.4 MiB |
| image reclaimable | 221.8 MiB |

## After

### PDF migration (applied)

| metric | value |
|--------|-------|
| PDF paths | 49 |
| distinct inodes | 3 |
| max links per inode | 34 |
| empty files | 0 |
| freed | 211.3 MiB |

### Image migration (applied)

| metric | value |
|--------|-------|
| image paths | 1,268 |
| distinct inodes | 102 |
| max links per inode | 34 |
| empty files | 0 |
| freed | 221.8 MiB |

### Total (unique-inode accounting)

| metric | before | after |
|--------|--------|-------|
| `service_work` | 489.8 MiB | **56.7 MiB** |
| unique inodes | 1,739 | 527 |
| files (paths) | 1,739 | 1,742 |
| reclaimed | — | **433.1 MiB** |

## Verification

- PDF: 49 paths, 0 empty, 3 distinct inodes, max 34 links.
- Images: 1,268 paths, 0 empty, 102 distinct inodes, max 34 links.
- Unique-inode total: 59,413,763 bytes (56.7 MiB).