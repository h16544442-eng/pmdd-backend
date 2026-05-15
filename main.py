from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
import shutil
import uuid
import json
from dotenv import load_dotenv

# Import our agents
from agents.agent1_preprocessor import run_agent1
from agents.agent2_pragmatic import run_agent2
from agents.agent3_semantic import run_agent3
from agents.agent4_statistics import run_agent4
from agents.agent5_orchestrator import run_agent5

load_dotenv()

app = FastAPI(title="PMDD Professional API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for analysis status and context
analysis_sessions = {}

@app.get("/config/api-key-status")
async def get_api_key_status():
    key = os.getenv("OPENAI_API_KEY")
    return {
        "is_configured": bool(key and key != "your_api_key_here"),
        "key_preview": f"{key[:4]}...{key[-4:]}" if key and len(key) > 8 else None
    }

@app.post("/session/create")
async def create_session():
    session_id = str(uuid.uuid4())
    analysis_sessions[session_id] = {
        "corpus_name": "",
        "file_path": "",
        "a1_result": None,
        "a2_result": None,
        "a3_result": None,
        "a4_result": None,
        "report": None,
        "pdf_url": None,
        "logs": ["Session initialized."]
    }
    return {"session_id": session_id}

@app.post("/session/{session_id}/upload")
async def upload_file_to_session(session_id: str, file: UploadFile = File(...)):
    if session_id not in analysis_sessions:
        return {"error": "Session not found"}
    
    upload_dir = "uploads"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, f"{session_id}_{file.filename}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    analysis_sessions[session_id]["file_path"] = file_path
    analysis_sessions[session_id]["logs"].append(f"File uploaded: {file.filename}")
    return {"status": "success", "file_path": file_path}

@app.post("/agent/1/{session_id}")
async def start_agent1(session_id: str, api_key: str = Form(None)):
    session = analysis_sessions.get(session_id)
    if not session or not session["file_path"]:
        return {"error": "No file uploaded for this session"}
    
    session["logs"].append(">>> Agent 1: Starting Preprocessing...")
    result = run_agent1(session["file_path"], api_key=api_key)
    print(f"DEBUG Agent 1 Result: {result}")
    
    if "error" in result:
        session["logs"].append(f"Agent 1 Error: {result['error']}")
        return result

    session["a1_result"] = result
    
    # Handle both old and new result formats for log message
    count = result.get('total_segments', len(result.get('segments', [])))
    session["logs"].append(f"Agent 1 Complete. Found {count} segments.")
    return result

@app.post("/agent/2/{session_id}")
async def start_agent2(session_id: str, limit: int = 5, api_key: str = Form(None)):
    session = analysis_sessions.get(session_id)
    if not session or not session.get("a1_result") or "segments" not in session["a1_result"]:
        return {"error": "Agent 1 must be run successfully first"}
    
    if api_key: os.environ["OPENAI_API_KEY"] = api_key
    session["logs"].append(f">>> Agent 2: Starting Pragmatic Analysis (Limit: {limit})...")
    
    try:
        result = run_agent2(session["a1_result"]["segments"], limit=limit, api_key=api_key)
        if "error" in result:
            session["logs"].append(f"Agent 2 Error: {result['error']}")
            return result
            
        session["a2_result"] = result
        session["logs"].append("Agent 2 Complete.")
        return result
    except Exception as e:
        session["logs"].append(f"Agent 2 System Error: {str(e)}")
        return {"error": str(e)}

@app.post("/agent/3/{session_id}")
async def start_agent3(session_id: str, limit: int = 5, api_key: str = Form(None)):
    session = analysis_sessions.get(session_id)
    if not session or not session.get("a2_result"):
        return {"error": "Agent 2 must be run successfully first"}
    
    if api_key: os.environ["OPENAI_API_KEY"] = api_key
    session["logs"].append(f">>> Agent 3: Starting Semantic Detection (Limit: {limit})...")
    
    try:
        result = run_agent3(session["a2_result"], limit=limit, api_key=api_key)
        if "error" in result:
            session["logs"].append(f"Agent 3 Error: {result['error']}")
            return result
            
        session["a3_result"] = result
        count = len(result.get('segments', []))
        session["logs"].append(f"Agent 3 Complete. Processed {count} segments.")
        return result
    except Exception as e:
        session["logs"].append(f"Agent 3 System Error: {str(e)}")
        return {"error": str(e)}

@app.post("/agent/4/{session_id}")
async def start_agent4(session_id: str, api_key: str = Form(None)):
    session = analysis_sessions.get(session_id)
    if not session or not session.get("a1_result") or "segments" not in session["a1_result"]:
        return {"error": "Agent 1 must be run successfully first"}
    
    if api_key: os.environ["OPENAI_API_KEY"] = api_key
    session["logs"].append(">>> Agent 4: Starting Statistical Analysis...")
    
    try:
        result = run_agent4(session["a1_result"]["segments"], api_key=api_key)
        if "error" in result:
            session["logs"].append(f"Agent 4 Error: {result['error']}")
            return result
            
        session["a4_result"] = result
        session["logs"].append(f"Agent 4 Complete. Analyzed {result.get('tokens_processed', 0)} tokens.")
        return result
    except Exception as e:
        session["logs"].append(f"Agent 4 System Error: {str(e)}")
        return {"error": str(e)}

@app.post("/agent/5/{session_id}")
async def start_agent5_orchestrator(session_id: str, corpus_name: str = "Analysis", api_key: str = Form(None)):
    session = analysis_sessions.get(session_id)
    if not all([session["a1_result"], session["a2_result"], session["a3_result"], session["a4_result"]]):
        return {"error": "All preceding agents must be run first"}
    
    if api_key: os.environ["OPENAI_API_KEY"] = api_key
    session["logs"].append(">>> Agent 5: Orchestrating Final Report...")
    report_text, pdf_path, synthesis_data = run_agent5(
        corpus_name, 
        session["a1_result"], 
        session["a2_result"], 
        session["a3_result"], 
        session["a4_result"],
        api_key=api_key
    )
    session["report"] = report_text
    session["pdf_url"] = pdf_path
    session["logs"].append("Agent 5 Complete. Report synthesized.")
    return {"report": report_text, "pdf_url": pdf_path}

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    return analysis_sessions.get(session_id, {"error": "Not found"})

@app.get("/download/{filename:path}")
async def download_file(filename: str):
    if os.path.exists(filename):
        return FileResponse(filename)
    return {"error": "File not found"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=10001)
