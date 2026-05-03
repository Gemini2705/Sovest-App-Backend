import os
import json
import pandas as pd
from typing import Literal, Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
from pathlib import Path
from supabase import create_client, Client

# -----------------------
# SETUP
# -----------------------
base_path = Path(__file__).resolve().parent
env_path = base_path / "ai_config.env"
load_dotenv(dotenv_path=env_path, override=False)

app = FastAPI(title="Sovest Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Gemini ---
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in ai_config.env")

llm_portfolio = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", google_api_key=api_key, temperature=0.2
)
llm_chat = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", google_api_key=api_key, temperature=0.7
)

# --- Supabase ---
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY")
if not supabase_url or not supabase_key:
    raise ValueError("SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not found in ai_config.env")

supabase: Client = create_client(supabase_url, supabase_key)


# =======================
# REQUEST / RESPONSE MODELS
# =======================
class LoginRequest(BaseModel):
    username: str
    passkey: str

class LoginResponse(BaseModel):
    user_id: int
    username: str

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str
    language: Literal["en", "hi"] = "en"
    conversation_history: Optional[List[ChatMessage]] = []
    portfolio_context: Optional[Dict[str, Any]] = None
    current_screen: Optional[str] = None
    user_id: Optional[int] = None       # NEW: when present, backend builds context

class ChatResponse(BaseModel):
    reply: str
    language: str

class PortfolioRequest(BaseModel):
    investment_amount: float
    risk_profile: Optional[Literal["averse", "neutral", "seeking"]] = "neutral"
    stock_cap: Optional[Literal["large cap", "mid cap", "small cap"]] = None
    language: Literal["en", "hi"] = "en"

class BuyStockRequest(BaseModel):
    user_id: int
    sym: str
    shares: float

class BuyPortfolioRequest(BaseModel):
    user_id: int
    portfolio: Dict[str, Any]
    raw_dump: Optional[str] = None

class WalletActionRequest(BaseModel):
    user_id: int
    amount: float


# =======================
# HELPERS
# =======================
NUMERIC_COLS = [
    "prev_close", "iep", "change", "change_pct",
    "final", "final_vol", "value", "ffm_cap",
    "52_high", "52_low",
]


def _coerce_num(val) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _sanitize_mock_data(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = (
                df[col].astype(str)
                       .str.strip()
                       .str.replace(",", "", regex=False)
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")
    keep_cols = [c for c in ("prev_close", "iep") if c in df.columns]
    if keep_cols:
        df = df.dropna(subset=keep_cols)
    return df


def _wallet_balance(user_id: int) -> float:
    res = supabase.table("transaction_table").select("type, amount").eq("user", user_id).execute()
    bal = 0.0
    for row in (res.data or []):
        t = row.get("type")
        amt = float(row.get("amount") or 0)
        if t in ("deposit", "sell"):
            bal += amt
        elif t in ("withdraw", "buy"):
            bal -= amt
    return round(bal, 2)


def _record_transaction(user_id: int, ttype: str, amount: float,
                        sym: Optional[str] = None,
                        shares: Optional[float] = None,
                        stock_price: Optional[float] = None,
                        reference_id: Optional[int] = None,
                        status: str = "completed"):
    payload = {
        "user": user_id,
        "type": ttype,
        "amount": amount,
        "sym": sym,
        "shares": shares,
        "stock_price": stock_price,
        "reference_id": reference_id,
        "status": status,
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    supabase.table("transaction_table").insert(payload).execute()


def _build_user_context(user_id: int) -> Optional[Dict[str, Any]]:
    """Pulls fresh holdings, wallet balance, and last 10 transactions from Supabase
       to give the AI real context about the user."""
    try:
        # holdings (with live prices)
        inv_res = supabase.table("investments_table").select("*").eq("user", user_id).execute()
        holdings = inv_res.data or []

        live_prices: Dict[str, float] = {}
        syms = list({h["sym"] for h in holdings if h.get("sym")})
        if syms:
            live = supabase.table("mock_data").select("sym, iep").in_("sym", syms).execute()
            for r in (live.data or []):
                p = _coerce_num(r.get("iep"))
                if p is not None:
                    live_prices[r["sym"]] = p

        total_invested = 0.0
        current_value = 0.0
        compact_holdings = []
        for h in holdings:
            amt = float(h.get("amount") or 0)
            shares = float(h.get("shares") or 0)
            sym = h.get("sym")
            live = live_prices.get(sym, float(h.get("stock_price") or 0))
            cur = round(live * shares, 2)
            total_invested += amt
            current_value += cur
            compact_holdings.append({
                "sym": sym,
                "shares": round(shares, 4),
                "buy_price": float(h.get("stock_price") or 0),
                "live_price": live,
                "invested": round(amt, 2),
                "current_value": cur,
                "pnl": round(cur - amt, 2),
            })

        balance = _wallet_balance(user_id)

        # last 10 transactions
        tx_res = supabase.table("transaction_table").select("*") \
            .eq("user", user_id).order("created_at", desc=True).limit(10).execute()
        tx_compact = []
        for t in (tx_res.data or []):
            tx_compact.append({
                "type": t.get("type"),
                "amount": t.get("amount"),
                "sym": t.get("sym"),
                "shares": t.get("shares"),
                "at": (t.get("created_at") or "")[:19],
            })

        pnl = round(current_value - total_invested, 2)
        pnl_pct = round((pnl / total_invested) * 100, 2) if total_invested > 0 else 0.0

        return {
            "wallet_balance": balance,
            "total_invested": round(total_invested, 2),
            "current_value": round(current_value, 2),
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "holdings_count": len(compact_holdings),
            "holdings": compact_holdings,
            "recent_transactions": tx_compact,
        }
    except Exception:
        return None


def get_language_instruction(language: str) -> str:
    instructions = {
        "en": "Respond in conversational English. Keep responses to 2-3 sentences. Use simple language a beginner Indian investor would understand. Use ₹ for currency.",
        "hi": "हिन्दी में जवाब दें, देवनागरी लिपि में। 2-3 वाक्यों में संक्षिप्त रखें। शुरुआती निवेशक के लिए सरल भाषा का उपयोग करें। मुद्रा के लिए ₹ का उपयोग करें।"
    }
    return instructions.get(language, instructions["en"])


def build_chat_system_prompt(language: str, portfolio_context: Optional[Dict],
                             current_screen: Optional[str]) -> str:
    base = """You are an AI investment assistant for Indian users on the 'Sovest' app.
You help users with stock analysis, portfolio creation, and investment questions.
You are friendly, concise, and avoid financial jargon unless necessary."""
    language_instr = get_language_instruction(language)
    context_str = ""

    if portfolio_context:
        context_str += (
            "\n\nThis is the user's CURRENT portfolio data, fetched live from the database. "
            "Use it when answering questions about their investments, performance, or wallet:\n"
            f"{json.dumps(portfolio_context, ensure_ascii=False, indent=2)}\n"
            "When the user says 'my portfolio', 'my holdings', 'my balance', 'my performance', "
            "or anything similar, refer to this data — do not say you don't have access to it."
        )
    if current_screen:
        screen_descriptions = {
            "home": "The user is currently viewing their home dashboard with portfolio summary.",
            "invest": "The user is currently browsing stocks to invest in.",
            "portfolio": "The user is currently viewing AI-generated portfolio recommendations.",
            "wallet": "The user is currently viewing their wallet and transactions.",
            "chat": "The user is in the chat interface."
        }
        context_str += f"\n\nContext: {screen_descriptions.get(current_screen, '')}"
    safety = "\n\nIMPORTANT: You provide educational guidance only. Always remind users that investments are subject to market risk when giving specific recommendations. Never guarantee returns."
    return f"{base}\n\n{language_instr}{context_str}{safety}"


# =======================
# AUTH
# =======================
@app.post("/api/login", response_model=LoginResponse)
async def login(req: LoginRequest):
    res = supabase.table("user_main").select("id, username, passkey") \
        .eq("username", req.username).limit(1).execute()
    rows = res.data or []
    if not rows:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    user = rows[0]
    if str(user.get("passkey")) != req.passkey:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return LoginResponse(user_id=user["id"], username=user["username"])


# =======================
# STOCKS
# =======================
@app.get("/api/stocks")
async def list_stocks():
    res = supabase.table("mock_data").select("*").execute()
    return {"stocks": res.data or []}


@app.get("/api/stocks/{sym}")
async def get_stock(sym: str):
    res = supabase.table("mock_data").select("*").eq("sym", sym).limit(1).execute()
    rows = res.data or []
    if not rows:
        raise HTTPException(status_code=404, detail="Stock not found")
    return rows[0]


# =======================
# INVESTMENTS / HOME
# =======================
@app.get("/api/home/{user_id}")
async def home(user_id: int):
    inv_res = supabase.table("investments_table").select("*").eq("user", user_id).execute()
    holdings = inv_res.data or []

    total_invested = 0.0
    current_value = 0.0
    enriched: List[Dict[str, Any]] = []

    syms = list({h["sym"] for h in holdings if h.get("sym")})
    live_prices: Dict[str, float] = {}
    if syms:
        live_res = supabase.table("mock_data").select("sym, iep").in_("sym", syms).execute()
        for row in (live_res.data or []):
            p = _coerce_num(row.get("iep"))
            if p is not None:
                live_prices[row["sym"]] = p

    for h in holdings:
        amt = float(h.get("amount") or 0)
        shares = float(h.get("shares") or 0)
        sym = h.get("sym")
        live = live_prices.get(sym, float(h.get("stock_price") or 0))
        cur_val = round(live * shares, 2)
        total_invested += amt
        current_value += cur_val
        enriched.append({**h, "live_price": live, "current_value": cur_val})

    return {
        "user_id": user_id,
        "holdings": enriched,
        "total_invested": round(total_invested, 2),
        "current_value": round(current_value, 2),
        "wallet_balance": _wallet_balance(user_id),
    }


@app.post("/api/buy-stock")
async def buy_stock(req: BuyStockRequest):
    stock_res = supabase.table("mock_data").select("sym, prev_close") \
        .eq("sym", req.sym).limit(1).execute()
    rows = stock_res.data or []
    if not rows:
        raise HTTPException(status_code=404, detail="Stock not found")
    price = _coerce_num(rows[0]["prev_close"])
    if price is None or price <= 0:
        raise HTTPException(status_code=500, detail="Invalid price for stock")

    amount = round(price * req.shares, 2)

    bal = _wallet_balance(req.user_id)
    if bal < amount:
        raise HTTPException(
            status_code=402,
            detail=f"Insufficient wallet balance. Need ₹{amount}, have ₹{bal}"
        )

    inv = supabase.table("investments_table").insert({
        "user": req.user_id,
        "sym": req.sym,
        "amount": amount,
        "stock_price": price,
        "shares": req.shares,
    }).execute()
    inv_id = (inv.data or [{}])[0].get("id")

    _record_transaction(
        user_id=req.user_id, ttype="buy", amount=amount,
        sym=req.sym, shares=req.shares, stock_price=price,
        reference_id=inv_id
    )
    return {"ok": True, "investment_id": inv_id, "amount": amount, "price": price}


@app.post("/api/buy-portfolio")
async def buy_portfolio(req: BuyPortfolioRequest):
    p = req.portfolio or {}
    allocations = p.get("allocation_details") or {}

    parsed_alloc: Dict[str, float] = {}
    for sym, val in allocations.items():
        n = _coerce_num(val if not isinstance(val, str) else val.replace("₹", ""))
        if n is not None:
            parsed_alloc[sym] = n

    total_cost = round(sum(parsed_alloc.values()), 2)
    if total_cost <= 0:
        raise HTTPException(status_code=400, detail="Portfolio has no valid allocations")

    bal = _wallet_balance(req.user_id)
    if bal < total_cost:
        raise HTTPException(
            status_code=402,
            detail=f"Insufficient wallet balance. Need ₹{total_cost}, have ₹{bal}"
        )

    syms = list(parsed_alloc.keys())
    price_res = supabase.table("mock_data").select("sym, prev_close").in_("sym", syms).execute()
    price_map: Dict[str, float] = {}
    for r in (price_res.data or []):
        n = _coerce_num(r.get("prev_close"))
        if n is not None and n > 0:
            price_map[r["sym"]] = n

    port_insert = supabase.table("portfolio_table").insert({
        "user": req.user_id,
        "raw_dump": req.raw_dump or json.dumps(p, ensure_ascii=False),
        "sym": ",".join(syms),
        "allocation": json.dumps(parsed_alloc),
        "risk_score": p.get("risk_score"),
        "expected_return": p.get("expected_return"),
        "sharpe_ratio": p.get("sharpe_ratio"),
    }).execute()
    portfolio_id = (port_insert.data or [{}])[0].get("id")

    created = []
    for sym, alloc_amount in parsed_alloc.items():
        price = price_map.get(sym)
        if not price or price <= 0:
            continue
        shares = round(alloc_amount / price, 4)
        inv = supabase.table("investments_table").insert({
            "user": req.user_id,
            "sym": sym,
            "amount": round(alloc_amount, 2),
            "stock_price": price,
            "shares": shares,
        }).execute()
        inv_id = (inv.data or [{}])[0].get("id")
        _record_transaction(
            user_id=req.user_id, ttype="buy", amount=round(alloc_amount, 2),
            sym=sym, shares=shares, stock_price=price, reference_id=inv_id
        )
        created.append({"sym": sym, "shares": shares, "amount": alloc_amount})

    return {"ok": True, "portfolio_id": portfolio_id, "investments": created, "total": total_cost}


# =======================
# WALLET
# =======================
@app.get("/api/wallet/{user_id}")
async def wallet(user_id: int):
    bal = _wallet_balance(user_id)
    tx = supabase.table("transaction_table").select("*") \
        .eq("user", user_id).order("created_at", desc=True).execute()
    return {"balance": bal, "transactions": tx.data or []}


@app.post("/api/wallet/deposit")
async def deposit(req: WalletActionRequest):
    if req.amount <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive")
    _record_transaction(req.user_id, "deposit", req.amount)
    return {"ok": True, "balance": _wallet_balance(req.user_id)}


@app.post("/api/wallet/withdraw")
async def withdraw(req: WalletActionRequest):
    if req.amount <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive")
    bal = _wallet_balance(req.user_id)
    if bal < req.amount:
        raise HTTPException(status_code=402, detail=f"Insufficient balance. Have ₹{bal}")
    _record_transaction(req.user_id, "withdraw", req.amount)
    return {"ok": True, "balance": _wallet_balance(req.user_id)}


# =======================
# CHAT (now context-aware)
# =======================
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # Build live context from Supabase if user_id provided
        portfolio_context = request.portfolio_context
        if request.user_id is not None and portfolio_context is None:
            portfolio_context = _build_user_context(request.user_id)

        system_prompt = build_chat_system_prompt(
            request.language, portfolio_context, request.current_screen
        )
        messages = [SystemMessage(content=system_prompt)]
        for msg in request.conversation_history[-10:]:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            else:
                messages.append(AIMessage(content=msg.content))
        messages.append(HumanMessage(content=request.message))
        response = llm_chat.invoke(messages)
        return ChatResponse(reply=response.content, language=request.language)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


# =======================
# PORTFOLIO GENERATION
# =======================
def generate_portfolio_logic(csv_data: str, investment: float, risk: str,
                             cap: Optional[str], language: str):
    language_note = ""
    if language == "hi":
        language_note = "\nNote: The user prefers Hindi. Keep symbol names in English."

    cap_clause = f"- Market Cap Preference: {cap}" if cap else "- Market Cap Preference: any"

    prompt_template = """
    Return ONLY a valid JSON object. Do not include any introductory text, markdown formatting outside of the JSON, or explanations.
    {language_note}

    Data Context:
    - Investment: ₹{investment}
    - Risk Profile: {risk}
    {cap_clause}
    - Stock Data: {csv_data}

    Task:
    Construct 5 distinct portfolios.
    Calculate Risk, Return, and Sharpe Ratio based on the provided CSV columns (using IEP and PREV. CLOSE for returns).
    NOTE: Empty cells in the CSV mean "data unavailable" — skip those values when computing metrics, do not treat them as zero.

    Required JSON Structure:
    {{
        "portfolios": [
            {{
                "portfolio_id": 1,
                "name": "Conservative Growth",
                "symbols": ["SYMBOL1", "SYMBOL2"],
                "allocation_details": {{"SYMBOL1": 5000, "SYMBOL2": 5000}},
                "risk_score": 0.00,
                "expected_return": 0.00,
                "sharpe_ratio": 0.00,
                "is_recommended": false
            }}
        ]
    }}

    IMPORTANT: allocation_details VALUES MUST BE PLAIN NUMBERS (no ₹ symbol, no commas, no quotes).
    The sum of allocation_details for each portfolio must equal {investment}.
    Mark exactly ONE portfolio with "is_recommended": true based on best Sharpe ratio for the user's risk profile.
    """
    prompt = PromptTemplate.from_template(prompt_template)
    chain = prompt | llm_portfolio
    response = chain.invoke({
        "investment": investment, "risk": risk, "cap_clause": cap_clause,
        "csv_data": csv_data, "language_note": language_note
    })
    try:
        cleaned = response.content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"raw_response": response.content, "error": "Could not parse JSON"}


@app.post("/api/generate-portfolios")
async def get_portfolios(request: PortfolioRequest):
    res = supabase.table("mock_data").select("*").execute()
    rows = res.data or []
    if not rows:
        raise HTTPException(status_code=404, detail="No stock data in mock_data table.")

    df = pd.DataFrame(rows)
    df = _sanitize_mock_data(df)

    if df.empty:
        raise HTTPException(status_code=500, detail="No usable rows after sanitization.")

    csv_sample = df.head(40).to_csv(index=False, na_rep="")
    return generate_portfolio_logic(
        csv_sample, request.investment_amount,
        request.risk_profile or "neutral",
        request.stock_cap, request.language
    )


# =======================
# HEALTH
# =======================
@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "Sovest Backend"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
