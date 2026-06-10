import os
import uuid
import json
from dotenv import load_dotenv
from flask import Flask, request, render_template, jsonify
from flask_cors import CORS

from livekit import api
from livekit.api import (
    LiveKitAPI,
    ListRoomsRequest,
    EncodedFileOutput,
    EncodedFileType,
    RoomCompositeEgressRequest,
    StopEgressRequest,
    RoomConfiguration,
    RoomAgentDispatch,
)

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------
load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

HOSPITAL_RECEPTION_AGENT = "hospital_reception_agent_1"
SUPPORTED_LANGUAGES = {"en", "hi", "ar"}


def normalize_language(raw_lang: str | None) -> str:
    candidate = (raw_lang or "en").strip().lower()
    return candidate if candidate in SUPPORTED_LANGUAGES else "en"

# --------------------------------------------------
# Flask App Setup
# --------------------------------------------------
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# --------------------------------------------------
# LiveKit Client Helper
# --------------------------------------------------
def lkapi() -> LiveKitAPI:
    if not LIVEKIT_URL or not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
        raise RuntimeError("Missing LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET in environment")
    return LiveKitAPI(LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)

# --------------------------------------------------
# Get All Active Rooms
# --------------------------------------------------
async def get_rooms():
    client = lkapi()
    try:
        rooms = await client.room.list_rooms(ListRoomsRequest())
        return {room.name for room in rooms.rooms}
    finally:
        await client.aclose()

# --------------------------------------------------
# Generate Unique Room Name
# --------------------------------------------------
async def generate_room_name():
    return "reception-" + uuid.uuid4().hex[:10]

# --------------------------------------------------
# Home — Hospital Reception UI
# --------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

# --------------------------------------------------
# GET TOKEN (dispatch hospital reception agent)
# --------------------------------------------------
@app.get("/getToken")
async def get_token():
    display_name = request.args.get("name", "visitor").strip() or "visitor"
    preferred_language = normalize_language(request.args.get("lang"))

    participant_identity = f"visitor-{uuid.uuid4().hex[:10]}"
    room_name = await generate_room_name()

    grant = api.VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
    )

    room_config = RoomConfiguration(
        agents=[
            RoomAgentDispatch(
                agent_name=HOSPITAL_RECEPTION_AGENT,
                metadata=json.dumps({
                    "role": "hospital_receptionist",
                    "visitor_identity": participant_identity,
                    "visitor_name": display_name,
                    "preferred_language": preferred_language,
                }),
            )
        ]
    )

    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(participant_identity)
        .with_name(display_name)
        .with_metadata(json.dumps({
            "role": "visitor",
            "target_agent": HOSPITAL_RECEPTION_AGENT,
            "preferred_language": preferred_language,
        }))
        .with_grants(grant)
        .with_room_config(room_config)
    )

    return jsonify({
        "token": token.to_jwt(),
        "room": room_name,
        "agent": HOSPITAL_RECEPTION_AGENT,
        "server_url": LIVEKIT_URL,
        "identity": participant_identity,
        "name": display_name,
        "language": preferred_language,
    })

# --------------------------------------------------
# START AUDIO EGRESS
# --------------------------------------------------
@app.post("/startAudioEgress")
async def start_audio_egress():
    data = request.get_json(force=True) or {}
    room_name = data.get("room")
    if not room_name:
        return jsonify({"error": "Missing 'room'"}), 400

    file_output = EncodedFileOutput(
        file_type=EncodedFileType.OGG,
        filepath=f"/out/{room_name}-{{time}}.ogg",
    )

    req = RoomCompositeEgressRequest(
        room_name=room_name,
        audio_only=True,
        file_outputs=[file_output],
    )

    client = lkapi()
    try:
        info = await client.egress.start_room_composite_egress(req)
        return jsonify({
            "egress_id": info.egress_id,
            "status": str(info.status),
        })
    finally:
        await client.aclose()

# --------------------------------------------------
# STOP EGRESS
# --------------------------------------------------
@app.post("/stopEgress")
async def stop_egress():
    data = request.get_json(force=True) or {}
    egress_id = data.get("egress_id")
    if not egress_id:
        return jsonify({"error": "Missing 'egress_id'"}), 400

    client = lkapi()
    try:
        info = await client.egress.stop_egress(StopEgressRequest(egress_id=egress_id))
        return jsonify({
            "egress_id": info.egress_id,
            "status": str(info.status),
        })
    finally:
        await client.aclose()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
