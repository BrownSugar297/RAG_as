# 📂 Data Directory

This folder is the **Knowledge Base** for the RAG pipeline.

### 🚀 How to use your own data:
1. **Move your file:** Ensure your `.txt` file is placed directly in this `/data` folder.
2. **Naming:** By default, the system looks for `sample.txt`. You can either:
   - Rename your file to `sample.txt` (overwriting the old one).
   - Or update the file path in `src/rag.py`.
3. **Rebuild:** Every time you change the data, you **MUST** rebuild the vector database:
   ```bash
   python main.py --rebuild