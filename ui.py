
from flask import Flask, render_template, request, jsonify
from backend import dialogue_mgmt_system, initialize_conversation

app = Flask(__name__)

# Global conversation state
conversation = initialize_conversation()
top_3_laptops = None
conversation_reco = []
@app.route("/")
def index():
    global conversation, top_3_laptops, conversation_reco
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global conversation, top_3_laptops, conversation_reco
    user_input = request.json.get("user_input")
    
    if user_input in ["exit", "end conversation", "quit", "stop"]:
        print("start exist")
        conversation = initialize_conversation()  # Reset conversation
        conversation_reco = []
        top_3_laptops = []

    # Process user input and get response
    response_data = dialogue_mgmt_system(user_input, conversation, top_3_laptops, conversation_reco)
    
    if not top_3_laptops:
        top_3_laptops = response_data.get("laptops", [])
        print("backedui", top_3_laptops)

    return jsonify({
        "response": response_data["response"],
        "laptops": response_data.get("laptops", [])
    })

if __name__ == "__main__":
    app.run(debug=True)
