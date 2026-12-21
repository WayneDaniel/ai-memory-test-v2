# AI Memory Test v2

This repository holds the exact test script (`ai_memory_test_v2.py`) and the pre-registered plan fingerprints (`pre-registration.txt`) for AI Memory Test v2. Anyone can check that those fingerprints match the plans locked before the runs, and can run the test themselves.

## Free local dry run

No API key is required:

```bash
python3 ai_memory_test_v2.py --provider fake
```

That uses a simulated model so you can practice the flow for free.

## Verify the script

Confirm you have the locked script, not a modified copy:

```bash
sha256sum ai_memory_test_v2.py
```

On macOS:

```bash
shasum -a 256 ai_memory_test_v2.py
```

The SHA-256 must be:

```
c799c01ecd1ad6edda9b1a0cf550c958644626ec26475dd764bdea6f71ca45ad
```

The same hash is recorded in `pre-registration.txt`.

## Plans and results

The two private `-plan.json` files and the raw results will be uploaded here after both full 3,200-trial runs finish.
