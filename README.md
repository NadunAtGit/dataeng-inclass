## Environment Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>



python -m venv .venv

.\.venv\Scripts\Activate.ps1


pip install -r requirements.txt
python src/run_pipeline.py --stage all
