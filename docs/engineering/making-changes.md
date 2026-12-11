# Making Changes & Contribution Matrix

Guidance for engineers and contributors modifying features or adding endpoints to DocTune Studio.

---

## 1. Task Matrix

| If you want to… | Touch these files |
| :--- | :--- |
| **Add a new fine-tuning algorithm** | `src/doctune/pipeline/` (`train_<method>.py`), `src/doctune/web/routers/training.py`, `src/doctune/web/templates/training.html` |
| **Add a new system configuration knob** | `src/doctune/services/config_service.py` (`FACTORY_DEFAULTS`), `src/doctune/web/templates/admin.html`, `docs/user/configuration.md` |
| **Add a new database model / column** | `src/doctune/db/models.py`, `src/doctune/db/migrations/`, `docs/architecture/data-and-storage.md` |
| **Modify branding or UI layout** | `src/doctune/web/templates/base.html`, `src/doctune/web/templates_config.py` |
| **Adjust hardware boundary clamping** | `src/doctune/services/system_service.py`, `src/doctune/services/config_service.py`, `tests/unit/` |
| **Add an API endpoint** | `src/doctune/web/routers/<domain>.py`, `docs/api/contract.md`, `docs/api/openapi.yaml`, `tests/integration/test_web.py` |
| **Add or update path/security guards** | `src/doctune/core/paths.py`, `src/doctune/core/security.py`, `tests/unit/test_security_core.py` |

---

## 2. Definition of Done (DoD)

Before pushing to **`dev`** or opening a Merge/Pull Request into **`main`**:

- [ ] Code is implemented cleanly with docstrings and type annotations.
- [ ] Any new configuration option has a fallback default in `FACTORY_DEFAULTS` and `.env.example` (if env-driven).
- [ ] Full automated test suite passes (`.venv/bin/pytest -q`).
- [ ] If a user-facing behavior changed, update `README.md` (keeping it $\le 150$ lines).
- [ ] If an API contract or container topology changed, update `docs/api/contract.md`, `docs/api/openapi.yaml`, and `docs/architecture/`.
- [ ] Add a bullet to `CHANGELOG.md` following Semantic Versioning.
