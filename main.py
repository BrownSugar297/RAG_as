import sys
import os
import gc
import time
from src.rag import get_vectorstore, run_rag
from src.evaluate import run_evaluation, print_report

def interactive_mode(vectorstore):
    """
    Enables a live chat session with your documents.
    This stays in a loop so you can ask multiple questions instantly.
    """
    print("\n" + "="*55)
    print("🚀 INTERACTIVE RAG MODE - Chat with your Knowledge Base")
    print("   (Type 'exit', 'quit', or 'q' to stop)")
    print("="*55)
    
    while True:
        try:
            # input() pauses the script and waits for your typing
            query = input("\n👤 Your Question: ").strip()
            
            if query.lower() in ["exit", "quit", "q"]:
                print("\nExiting interactive mode...")
                break
            
            if not query:
                continue
                
            print("🔍 Searching and generating answer...")
            
            start_time = time.time()
            
            # This calls the Groq LLM + ChromaDB retrieval logic
            answer, contexts = run_rag(query, vectorstore)
            
            end_time = time.time()
            
            print(f"\n💡 ANSWER ({round(end_time - start_time, 2)}s):")
            print("-" * 40)
            print(answer)
            print("-" * 40)
            print(f"📚 Sources used: {len(contexts)} chunks found in ChromaDB.")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error during query: {e}")

def main():
    print("\n" + "=" * 50)
    print("      RAGAS FRAMEWORK: GROQ + CHROMADB")
    print("=" * 50)

    # Step 1: Initialize Vector Store
    # Rebuilds the database ONLY if you run: python main.py --rebuild
    rebuild_flag = "--rebuild" in sys.argv
    vectorstore = get_vectorstore(force_rebuild=rebuild_flag)

    # Step 2: MODE SELECTOR
    # Using 'if/else' prevents the evaluation from running when you just want to chat.
    if "--query" in sys.argv:
        interactive_mode(vectorstore)
    else:
        # This part ONLY runs if you don't use the --query flag.
        print("\n[📊 Starting RAGAS quality evaluation...]")
        print("This will test your pipeline against Ground Truth questions.")
        
        result = run_evaluation(vectorstore)
        print_report(result)
        
        print("\n💡 Pro-Tip: To chat manually, run: python main.py --query")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Critical System Error: {e}")
    finally:
        # CRITICAL FOR WINDOWS: These three lines stop the AttributeError/RLock errors.
        print("\nCleaning up resources and closing threads...")
        gc.collect()
        time.sleep(1)
        
        print("✅ Session finished cleanly.")
        # Instant kill to stop background library threads from crashing
        os._exit(0)