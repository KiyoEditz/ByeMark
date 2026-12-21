# ByeMark — Kaggle Account Config & Priority System

ByeMark automatically selects which Kaggle account to deploy to using a **2-level priority system**:

| Priority | Source | Behavior |
| :---: | :--- | :--- |
| **1 (Highest)** | `deploy/config/kaggle.json` | Used automatically whenever this file exists and contains a valid `username` + `key` (or `token`) that is not a placeholder. |
| **2 (Fallback)** | Global Kaggle CLI package (`~/.kaggle/kaggle.json` or `KAGGLE_*` env vars) | Used automatically if `deploy/config/kaggle.json` is missing, empty, or still contains template placeholders. |

> **Security:** `deploy/config/kaggle.json` is listed in `.gitignore` and is **explicitly excluded** from `byemark_bundle.zip`, so your API key is never committed to GitHub or uploaded into a Kaggle dataset.

---

## 1. Kaggle Account Requirements

1. **Phone Verified:** Visit [kaggle.com/settings](https://www.kaggle.com/settings) and verify your phone number (required by Kaggle to enable GPU + Internet in kernels).
2. **Weekly GPU Quota:** Free Kaggle accounts include ~30 hours/week of GPU runtime and up to 2 concurrent batch GPU sessions.

---

## 2. Setting Up a Project-Local Account (Priority 1)

1. Open [kaggle.com/settings](https://www.kaggle.com/settings) → **API** → **Create New Token** to download `kaggle.json`.
2. Copy it to:
   ```text
   deploy/config/kaggle.json
   ```
3. Format (see `kaggle.json.example`):
   ```json
   {
     "username": "your_kaggle_username",
     "key": "your_kaggle_api_key"
   }
   ```
   *(New `KGAT_...` tokens are also supported via `"key"` or `"token"`.)*

To switch back to your global Kaggle CLI account (Priority 2), simply remove or rename `deploy/config/kaggle.json`.

---

## 3. Deploying ByeMark to Kaggle GPU

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy\kaggle\deploy_server.ps1
```

- Automatically generates `kernel-metadata.json` for whichever account is active (Priority 1 or Priority 2)—no manual edits needed when switching accounts.
- Prints the live Cloudflare Quick Tunnel URL (`https://...trycloudflare.com`) directly in your terminal.
- **Quota Protection:**
  - Press **`Ctrl + C`** anytime to shut down the Kaggle GPU kernel immediately.
  - Auto-shuts down after **30 minutes** (`-DurationMinutes 30`) or **90 seconds** after an unexpected terminal disconnect.
