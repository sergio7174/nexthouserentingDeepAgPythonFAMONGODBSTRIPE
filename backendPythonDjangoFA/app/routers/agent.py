# app/routers/agent.py
from datetime import datetime, timezone
import json
import os
import time
from typing import Annotated, Any, TypedDict

from bson import ObjectId
from bson.errors import InvalidId
from dotenv import load_dotenv
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.db.mongoDb import get_bookings_collection, get_database

load_dotenv()

router = APIRouter(prefix="/api/agent", tags=["agent"])

MAX_MESSAGE_LENGTH = 2000
MAX_THREAD_ID_LENGTH = 120
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_REQUESTS = 20

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
DEFAULT_TENANT_ID = os.getenv("DEFAULT_TENANT_ID", "").strip()

print(f"[AgentRouter] OpenRouter API key configured: {bool(OPENROUTER_API_KEY)}")

_rate_limit_buckets: dict[str, list[float]] = {}


class AgentTurnPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    thread_id: str | None = None
    message: str | None = None
    decision: str | dict[str, Any] | None = None
    tenant_id: str | None = None


class ListHousesInput(BaseModel):
    limit: int = Field(default=5, ge=1, le=25)


class CreateBookingInput(BaseModel):
    house_id: str = Field(description="House ObjectId or houseCode such as ARTPTO05")
    tenant_id: str = Field(
        default="unknown",
        description="Tenant User ObjectId if provided, otherwise 'unknown'",
    )
    check_in_date: str = Field(description="Check-in date in YYYY-MM-DD format")
    check_out_date: str = Field(description="Check-out date in YYYY-MM-DD format")


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _get_houses_collection():
    return get_database()["houses"]


def _get_users_collection():
    return get_database()["users"]


def _is_valid_object_id(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        ObjectId(value.strip())
        return True
    except InvalidId:
        return False


def _to_object_id(value: Any) -> ObjectId | None:
    if isinstance(value, ObjectId):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return ObjectId(value.strip())
    except InvalidId:
        return None


def _check_rate_limit(client_key: str) -> bool:
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS
    timestamps = [ts for ts in _rate_limit_buckets.get(client_key, []) if ts > window_start]
    if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        _rate_limit_buckets[client_key] = timestamps
        return False
    timestamps.append(now)
    _rate_limit_buckets[client_key] = timestamps
    return True


def _validate_turn_body(raw_body: dict[str, Any]) -> tuple[bool, int, str]:
    thread_id = raw_body.get("thread_id")
    message = raw_body.get("message")
    decision = raw_body.get("decision")
    tenant_id = raw_body.get("tenant_id")

    if not isinstance(thread_id, str) or len(thread_id.strip()) == 0:
        return False, 400, "thread_id is required"

    if len(thread_id.strip()) > MAX_THREAD_ID_LENGTH:
        return False, 400, f"thread_id exceeds {MAX_THREAD_ID_LENGTH} character limit"

    if message is not None and not isinstance(message, str):
        return False, 400, "message must be a string"

    if isinstance(message, str) and len(message) > MAX_MESSAGE_LENGTH:
        return False, 400, f"message exceeds {MAX_MESSAGE_LENGTH} character limit"

    if decision is None and (not isinstance(message, str) or len(message.strip()) == 0):
        return False, 400, "message is required when decision is not provided"

    if tenant_id is not None and not isinstance(tenant_id, str):
        return False, 400, "tenant_id must be a string"

    if decision is not None:
        is_valid_str = isinstance(decision, str) and decision in {"approve", "reject"}
        is_valid_obj = (
            isinstance(decision, dict)
            and isinstance(decision.get("approved"), bool)
        )
        if not (is_valid_str or is_valid_obj):
            return (
                False,
                400,
                'Invalid decision payload. Expected "approve", "reject", or { approved: boolean }.',
            )

    return True, 200, ""


async def _find_house_by_id_or_code(house_identifier: str) -> dict[str, Any] | None:
    houses_col = _get_houses_collection()
    oid = _to_object_id(house_identifier)
    if oid is not None:
        by_id = await houses_col.find_one({"_id": oid})
        if by_id:
            return by_id
    return await houses_col.find_one({"houseCode": house_identifier})


async def _resolve_tenant_info(raw_tenant_id: str | None = None) -> dict[str, Any]:
    users_col = _get_users_collection()

    if raw_tenant_id and _is_valid_object_id(raw_tenant_id):
        oid = ObjectId(raw_tenant_id.strip())
        user_by_id = await users_col.find_one({"_id": oid})
        if user_by_id:
            return {
                "tenantId": user_by_id["_id"],
                "tenantfullname": user_by_id.get("fullname")
                or user_by_id.get("fullName")
                or user_by_id.get("name"),
                "tenantemail": user_by_id.get("email"),
            }
        return {
            "tenantId": oid,
            "tenantfullname": None,
            "tenantemail": None,
        }

    if DEFAULT_TENANT_ID and _is_valid_object_id(DEFAULT_TENANT_ID):
        default_oid = ObjectId(DEFAULT_TENANT_ID)
        default_user = await users_col.find_one({"_id": default_oid})
        return {
            "tenantId": default_user["_id"] if default_user else default_oid,
            "tenantfullname": (default_user or {}).get("fullname")
            or (default_user or {}).get("fullName")
            or (default_user or {}).get("name"),
            "tenantemail": (default_user or {}).get("email"),
        }

    fallback_user = await users_col.find_one({})
    if fallback_user:
        return {
            "tenantId": fallback_user["_id"],
            "tenantfullname": fallback_user.get("fullname")
            or fallback_user.get("fullName")
            or fallback_user.get("name"),
            "tenantemail": fallback_user.get("email"),
        }

    return {
        "tenantId": None,
        "tenantfullname": None,
        "tenantemail": None,
    }


def _parse_iso_date(date_str: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


@tool("list_houses", args_schema=ListHousesInput)
async def list_houses_tool(limit: int = 5) -> str:
    """List available rental houses from MongoDB."""
    houses_col = _get_houses_collection()
    projection = {"houseCode": 1, "city": 1, "state": 1, "RentPrice": 1}
    cursor = houses_col.find({}, projection).limit(limit)
    docs = await cursor.to_list(length=limit)
    serialized = [
        {
            **{k: v for k, v in doc.items() if k != "_id"},
            "_id": str(doc["_id"]),
        }
        for doc in docs
    ]
    return json.dumps(serialized)


@tool("create_booking", args_schema=CreateBookingInput)
async def create_booking_tool(
    house_id: str,
    check_in_date: str,
    check_out_date: str,
    tenant_id: str = "unknown",
    config: RunnableConfig | None = None,
) -> str:
    """Create a house booking in MongoDB after human approval using a house ID or houseCode."""
    configurable = (config or {}).get("configurable", {})
    effective_tenant_id = configurable.get("tenant_id") or tenant_id

    decision = interrupt(
        {
            "action": "create_booking",
            "args": {
                "house_id": house_id,
                "tenant_id": effective_tenant_id,
                "check_in_date": check_in_date,
                "check_out_date": check_out_date,
            },
        }
    )

    approved = decision == "approve" or (
        isinstance(decision, dict) and decision.get("approved") is True
    )
    if not approved:
        return json.dumps(
            {
                "status": "rejected",
                "message": "Booking creation was rejected by the user; no database record was created.",
            }
        )

    house_doc = await _find_house_by_id_or_code(house_id)
    if not house_doc:
        return json.dumps(
            {
                "status": "error",
                "message": f'House not found for identifier "{house_id}".',
            }
        )

    check_in = _parse_iso_date(check_in_date)
    check_out = _parse_iso_date(check_out_date)
    has_valid_dates = check_in is not None and check_out is not None

    if check_in is not None and check_out is not None:
        rental_days = max(0, round((check_out - check_in).total_seconds() / 86400))
    else:
        rental_days = 0

    nightly_rate = float(house_doc.get("RentPrice") or 0)
    total_amount = nightly_rate * max(1, rental_days)
    tenant_info = await _resolve_tenant_info(effective_tenant_id)
    now = datetime.now(timezone.utc)

    booking_payload: dict[str, Any] = {
        "ownerId": house_doc.get("ownerId"),
        "ownerfullname": house_doc.get("ownerfullname"),
        "owneremail": house_doc.get("owneremail"),
        "houseId": house_doc.get("_id"),
        "houseCode": house_doc.get("houseCode"),
        "state": house_doc.get("state"),
        "city": house_doc.get("city"),
        "street": house_doc.get("street"),
        "image": house_doc.get("image"),
        "bookedAt": now,
        "ContractInitDay": check_in if check_in is not None else now,
        "leftdays": rental_days,
        "RentPrice": nightly_rate,
        "initialAmountToPay": total_amount,
        "paymentStatus": "unpaid",
        "notification": f"Stay {check_in_date} to {check_out_date}"[:100],
    }

    if tenant_info.get("tenantId") is not None:
        booking_payload["tenantId"] = tenant_info["tenantId"]
    if tenant_info.get("tenantfullname"):
        booking_payload["tenantfullname"] = tenant_info["tenantfullname"]
    if tenant_info.get("tenantemail"):
        booking_payload["tenantemail"] = tenant_info["tenantemail"]

    bookings_col = get_bookings_collection()
    insert_result = await bookings_col.insert_one(booking_payload)
    booking_id_str = str(insert_result.inserted_id)
    tenant_id_out = (
        str(booking_payload["tenantId"]) if booking_payload.get("tenantId") else None
    )

    return json.dumps(
        {
            "status": "created",
            "bookingId": booking_id_str,
            "tenantId": tenant_id_out,
            "houseCode": booking_payload.get("houseCode"),
            "paymentStatus": booking_payload.get("paymentStatus"),
        }
    )


tools = [list_houses_tool, create_booking_tool]
tool_node = ToolNode(tools)


def _build_llm():
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required to initialize the rental agent."
        )
    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        temperature=0,
        max_completion_tokens=512,
        api_key=SecretStr(OPENROUTER_API_KEY),
        base_url="https://openrouter.ai/api/v1",
    ).bind_tools(tools)


async def call_model(state: AgentState) -> dict[str, Any]:
    llm = _build_llm()
    system_prompt = SystemMessage(
        content="You are a concise rental assistant. Use list_houses for lookups and create_booking when asked to book a house."
    )
    response = await llm.ainvoke([system_prompt, *state["messages"]])
    return {"messages": [response]}


checkpointer = MemorySaver()
graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", call_model)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END,
    },
)
graph_builder.add_edge("tools", "agent")
graph = graph_builder.compile(checkpointer=checkpointer)


def _extract_auth_tenant_id(request: Request) -> str | None:
    auth_obj = getattr(request.state, "auth", None)
    if isinstance(auth_obj, dict):
        tenant = auth_obj.get("tenantId")
        if isinstance(tenant, str) and tenant.strip():
            return tenant.strip()
    header_tenant = request.headers.get("x-tenant-id")
    if header_tenant and header_tenant.strip():
        return header_tenant.strip()
    return None


@router.post("/turn")
async def agent_turn(request: Request, payload: AgentTurnPayload):
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(client_ip):
        return JSONResponse(
            status_code=429,
            content={
                "message": "Too many agent requests. Please wait a minute and try again."
            },
        )

    raw_body = payload.model_dump()
    is_valid, status_code, error_msg = _validate_turn_body(raw_body)
    if not is_valid:
        return JSONResponse(status_code=status_code, content={"message": error_msg})

    scoped_thread_id_for_error: str | None = None

    try:
        assert payload.thread_id is not None
        decision = payload.decision

        verified_tenant_id = _extract_auth_tenant_id(request)
        if not verified_tenant_id:
            resolved = await _resolve_tenant_info(payload.tenant_id)
            if resolved.get("tenantId") is not None:
                verified_tenant_id = str(resolved["tenantId"])

        if not verified_tenant_id:
            print("[AgentRouter] Rejected agent turn due to missing tenant context")
            return JSONResponse(
                status_code=401,
                content={"message": "Authenticated tenant context required"},
            )

        raw_thread_id = payload.thread_id.strip()
        scoped_thread_id = (
            raw_thread_id
            if raw_thread_id.startswith(f"{verified_tenant_id}::")
            else f"{verified_tenant_id}::{raw_thread_id}"
        )
        scoped_thread_id_for_error = scoped_thread_id

        config: RunnableConfig = {
            "configurable": {
                "thread_id": scoped_thread_id,
                "tenant_id": verified_tenant_id,
            },
            "metadata": {
                "tenant_id": verified_tenant_id,
                "raw_thread_id": raw_thread_id,
                "scoped_thread_id": scoped_thread_id,
                "is_resume": decision is not None,
            },
        }

        if decision is not None:
            snapshot = await graph.aget_state(config)
            checkpoint_tenant_id = (
                (snapshot.config or {}).get("configurable", {}) or {}
            ).get("tenant_id")

            tasks = getattr(snapshot, "tasks", None) or []
            if len(tasks) == 0:
                print(
                    f"[AgentRouter] Rejected HITL resume (no active interrupted task): {scoped_thread_id}"
                )
                return JSONResponse(
                    status_code=409,
                    content={
                        "message": "No interrupted workflow found for this thread to resume"
                    },
                )

            if checkpoint_tenant_id and checkpoint_tenant_id != verified_tenant_id:
                print(
                    f"[AgentRouter] Rejected HITL resume (cross-tenant mismatch): {scoped_thread_id}"
                )
                return JSONResponse(
                    status_code=403,
                    content={"message": "Forbidden: thread belongs to another tenant"},
                )

        if decision is not None:
            graph_input: Any = Command(resume=decision)
        else:
            trimmed_message = (payload.message or "").strip()
            graph_input = {"messages": [HumanMessage(content=trimmed_message)]}

        result = await graph.ainvoke(graph_input, config)

        created_booking_id: str | None = None
        created_tenant_id: str | None = None

        messages = result.get("messages", []) if isinstance(result, dict) else []
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage) and isinstance(msg.content, str):
                try:
                    parsed = json.loads(msg.content)
                    if isinstance(parsed, dict) and parsed.get("status") == "created":
                        if parsed.get("bookingId"):
                            created_booking_id = str(parsed["bookingId"])
                        if parsed.get("tenantId"):
                            created_tenant_id = str(parsed["tenantId"])
                        break
                except Exception:
                    pass

        interrupt_values: list[Any] = []
        raw_interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
        if isinstance(raw_interrupts, list) and len(raw_interrupts) > 0:
            for item in raw_interrupts:
                interrupt_values.append(getattr(item, "value", item))

        if not interrupt_values:
            latest_snapshot = await graph.aget_state(config)
            for task in getattr(latest_snapshot, "tasks", None) or []:
                for intr in getattr(task, "interrupts", None) or []:
                    interrupt_values.append(getattr(intr, "value", intr))

        if len(interrupt_values) > 0:
            print(
                f"[AgentRouter] Agent turn paused at HITL interrupt -> thread={scoped_thread_id}"
            )
            return JSONResponse(
                status_code=200,
                content={
                    "thread_id": scoped_thread_id,
                    "status": "interrupted",
                    "interrupts": interrupt_values,
                    "reply": "",
                },
            )

        last_msg = messages[-1] if messages else None
        reply = (
            last_msg.content
            if isinstance(last_msg, AIMessage) and isinstance(last_msg.content, str)
            else ""
        )

        response_body: dict[str, Any] = {
            "thread_id": scoped_thread_id,
            "status": "completed",
            "interrupts": [],
            "reply": reply,
        }
        if created_booking_id:
            response_body["booking_id"] = created_booking_id
        if created_tenant_id:
            response_body["tenant_id"] = created_tenant_id

        print(
            f"[AgentRouter] Agent turn completed -> thread={scoped_thread_id}, booking_id={created_booking_id}"
        )
        return JSONResponse(status_code=200, content=response_body)
    except Exception as exc:
        print(
            f"[AgentRouter] Failed to process agent turn (thread={scoped_thread_id_for_error}): {exc}"
        )
        return JSONResponse(
            status_code=500,
            content={"message": "Failed to process agent turn"},
        )