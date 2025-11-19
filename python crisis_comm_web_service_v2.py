import os
import csv
import json
import numpy as np
from flask import Flask, request, render_template_string, jsonify, session, send_file
import google.generativeai as genai

# --- 1. CONFIGURATIE EN INITIALISATIE ---

# Configureer de API key via een omgevingsvariabele
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

# Flask App Initialisatie
app = Flask(__name__)
# Gebruik een geheime sleutel voor sessiebeheer (nodig voor de chatgeschiedenis)
app.secret_key = os.urandom(24) 

# Globale variabelen voor het laden van de data
INPUT_CSV = 'afbeeldingen_beschrijvingen_embed.csv'
SIMILARITY_THRESHOLD = 0.6
CHAT_MODEL_NAAM = 'gemini-flash-latest'
EMBEDDING_MODEL_NAAM = 'models/embedding-001'

# Globale variabele voor de database (wordt eenmaal geladen)
IMAGE_DATABASE = []
# Global lookup dictionary: filename -> full_path (Nodig voor /images route)
PATH_LOOKUP = {} 


# --- 2. DATA EN EMBEDDING FUNCTIES (Aangepast voor webservice) ---

def load_data_from_csv(file_path):
    """Leest de gegevens en embeddings uit het CSV-bestand."""
    global PATH_LOOKUP
    data = []
    try:
        with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
            csv_reader = csv.reader(csvfile, delimiter=';') 
            next(csv_reader)
            for row in csv_reader:
                if len(row) == 4:
                    filename, description, embedding_str, path = row
                    
                    try:
                        # Gebruik de schone numpy array conversie
                        embedding_list = [float(x) for x in embedding_str.strip('[]').split(',')]
                        embedding = np.array(embedding_list, dtype=np.float64)
                    except ValueError:
                        print(f"Waarschuwing: Fout bij parsen embedding voor {filename}. Overslaan.")
                        continue
                        
                    data.append({
                        'filename': filename,
                        'description': description,
                        'embedding': embedding,
                        'path': path
                    })
                    # Vul de lookup map voor de /images route
                    PATH_LOOKUP[filename] = path 

    except FileNotFoundError:
        print(f"FATALE FOUT: Het bestand '{file_path}' is niet gevonden. Zorg dat het in dezelfde map staat.")
        return None
    except Exception as e:
        print(f"FATALE FOUT bij het inlezen van CSV: {e}")
        return None
    return data

def get_query_embedding(query):
    """Genereert een numerieke vector (embedding) voor de zoekvraag."""
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL_NAAM,
            content=query,
            task_type="retrieval_query"
        )
        return np.array(result['embedding'], dtype=np.float64)
    except Exception as e: # Algemene foutafhandeling
        print(f"API FOUT bij embedding: {e}")
        return None

def find_all_matches(query_embedding, data, threshold):
    """Vindt alle matches boven een bepaalde gelijkenisdrempel."""
    matches = []
    if not isinstance(query_embedding, np.ndarray) or data is None:
        return matches

    for item in data:
        # Bereken de cosinusgelijkenis
        similarity = np.dot(query_embedding, item['embedding']) / (np.linalg.norm(query_embedding) * np.linalg.norm(item['embedding']))
        
        if similarity >= threshold:
            matches.append({
                'filename': item['filename'],
                'description': item['description'],
                'similarity': float(similarity), 
                'path': item['path']
            })
    
    matches.sort(key=lambda x: x['similarity'], reverse=True)
    return matches

def generate_chat_response(user_query, matches, chat_session):
    """Genereert een samenhangend tekstueel antwoord met behulp van de chatbot."""
    
    top_matches = matches[:5]
    matches_prompt_list = []
    
    if top_matches:
        for m in top_matches:
            # We gebruiken de description en het pad in de prompt
            matches_prompt_list.append(f"match: {m['description']}. pad: {m['path']}")
    
        matches_prompt = "\n".join(matches_prompt_list)
        
        # Voeg de zoekcontext toe aan de chatgeschiedenis
        chat_session.send_message(f"Gebruiker heeft zojuist gezocht op: '{user_query}'. De relevante objecten uit de database zijn: {matches_prompt}.")

        # 2. Vraag de chatbot om een antwoord op basis van de context
        # --- AANGEPASTE PROMPT VOOR FEITELIJKE UITLEG ---
        response_prompt = (
            f"Analyseer de {len(top_matches)} meest relevante beelden voor de zoekopdracht '{user_query}'. "
            f"Genereer een beknopte, feitelijke uitleg van de beelden in de volgende structuur:\n\n"
            f"1. Beeld: [Korte beschrijving van de eerste afbeelding] - Relevantie: [Waarom het past bij de zoekopdracht]\n"
            f"2. Beeld: [Korte beschrijving van de tweede afbeelding] - Relevantie: [Waarom het past bij de zoekopdracht]\n"
            f"3. Beeld: [Korte beschrijving van de derde afbeelding] - Relevantie: [Waarom het past bij de zoekopdracht]\n\n"
            f"Eindig de reactie met een vriendelijke vraag of de gebruiker nog meer wil weten over deze beelden of de interventie."
        )
        
        response = chat_session.send_message(response_prompt)
        
        # Haal de top 3 matches op om samen met de tekst terug te sturen
        relevant_images = [{"path": m['path'], "description": m['description'], "filename": m['filename']} for m in top_matches[:3]]
        
        return {
            "text": response.text.strip(),
            "images": relevant_images
        }
    else:
        # Geen matches gevonden, stuur een standaard antwoord
        return {
            "text": "Ik heb geen relevante beelden kunnen vinden die voldoen aan de drempelwaarde. Probeer een andere, meer specifieke zoekterm.",
            "images": []
        }

# --- 3. FLASK ROUTES ---

# Functie om de Content-objecten veilig te serialiseren voor de sessie
def serialize_history(history):
    return [{'role': msg.role, 'text': msg.parts[0].text} for msg in history]

# Functie om de Content-objecten te reconstrueren uit de sessie
def deserialize_history(serialized_history):
    return [{'role': msg['role'], 'parts': [{'text': msg['text']}]} for msg in serialized_history]


@app.before_request
def setup_chat_session():
    """Zorgt ervoor dat elke sessie een actieve Gemini Chat heeft."""
    if 'chat_history' not in session:
        try:
            chat = genai.GenerativeModel(CHAT_MODEL_NAAM).start_chat(history=[])
            chat.send_message("Je bent een virtuele assistent die de communicatieverantwoordelijke van een brandweerzone helpt bij het vinden van beelden voor crisiscommunicatie.")
            
            session['chat_history'] = serialize_history(chat.history) 
            print(f"Nieuwe chat sessie gestart.")
        except Exception as e:
            print(f"Fout bij starten chat: {e}")
            session['chat_history'] = [] 

@app.route('/images/<filename>')
def serve_image(filename):
    """SERVEERT DE LOKALE AFBEELDING VIA DE WEBSERVICE."""
    full_path = PATH_LOOKUP.get(filename)
    
    if full_path and os.path.exists(full_path):
        # BELANGRIJK: send_file stuurt de lokale file veilig naar de browser.
        return send_file(full_path, mimetype='image/jpeg')
    else:
        # Geef een 404 als de file niet wordt gevonden of als het pad niet in de lookup map staat.
        return jsonify({"error": "Afbeelding niet gevonden of ontoegankelijk."}), 404


@app.route('/')
def index():
    """Serveert de HTML-interface voor de chatbot."""
    return render_template_string("""
<!DOCTYPE html>
<html lang="nl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Crisis Communicatie Assistent (Beta)</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        body { font-family: 'Inter', sans-serif; background-color: #f7f7f7; }
        .chat-container { max-width: 900px; margin: 40px auto; background-color: white; border-radius: 12px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); overflow: hidden; }
        .message-user { background-color: #e0f2f1; border-radius: 10px; padding: 10px; margin-bottom: 8px; align-self: flex-end; max-width: 80%; }
        .message-bot { background-color: #f0f4f8; border-radius: 10px; padding: 10px; margin-bottom: 8px; align-self: flex-start; max-width: 80%; }
        .image-card { border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; transition: transform 0.2s; cursor: pointer; height: 250px; }
        .image-card:hover { transform: translateY(-3px); box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); }
        .image-preview { width: 100%; height: 120px; object-fit: cover; }
    </style>
</head>
<body class="p-4">
    <div class="chat-container flex flex-col h-[85vh]">
        <header class="bg-red-600 text-white p-4 text-center rounded-t-xl">
            <h1 class="text-2xl font-bold">🚨 Brandweer Communicatie Assistent</h1>
            <p class="text-sm">Zoek beelden en genereer social media teksten.</p>
        </header>

        <div id="chat-box" class="flex-grow p-4 overflow-y-auto space-y-4">
            <!-- Initial bericht -->
            <div class="message-bot">Welkom! Beschrijf de situatie (bv. "Brand in parkeergarage, veel rook") om relevante foto's te vinden en een post te genereren.</div>
        </div>

        <div id="image-results-container" class="bg-gray-100 p-4 border-t border-gray-200">
            <h2 class="text-sm font-semibold mb-2 text-gray-700">Gevonden Beelden (Top 3)</h2>
            <div id="image-results" class="flex space-x-4 overflow-x-auto pb-2">
                <!-- Afbeeldingen worden hier geladen -->
            </div>
        </div>

        <div class="p-4 border-t border-gray-200 flex space-x-3">
            <input type="text" id="user-input" placeholder="Beschrijf de interventie of stel een vervolgvraag..." class="flex-grow p-3 border border-gray-300 rounded-lg focus:ring-red-500 focus:border-red-500">
            <button id="send-button" onclick="sendMessage()" class="bg-red-600 hover:bg-red-700 text-white font-semibold py-3 px-6 rounded-lg transition duration-150 shadow-md">
                Zoek & Genereer
            </button>
        </div>
    </div>

    <script>
        const chatBox = document.getElementById('chat-box');
        const userInput = document.getElementById('user-input');
        const imageResults = document.getElementById('image-results');

        function appendMessage(sender, text) {
            const messageDiv = document.createElement('div');
            messageDiv.className = sender === 'user' ? 'message-user ml-auto' : 'message-bot mr-auto';
            messageDiv.innerHTML = sender === 'user' ? `<strong>Jij:</strong> ${text}` : `<strong>Assistent:</strong> ${text}`;
            chatBox.appendChild(messageDiv);
            chatBox.scrollTop = chatBox.scrollHeight;
        }

        function displayImages(images) {
            imageResults.innerHTML = '';
            if (images.length === 0) {
                 imageResults.innerHTML = '<p class="text-gray-500 italic">Geen beelden gevonden boven de relevantiedrempel.</p>';
                 return;
            }

            images.forEach(img => {
                const card = document.createElement('div');
                card.className = 'image-card min-w-[200px] bg-white';
                card.innerHTML = `
                    <img src="/images/${img.filename}" alt="${img.description.substring(0, 50)}" class="image-preview">
                    <div class="p-3">
                        <p class="text-xs font-medium text-gray-800 truncate mb-1">${img.filename}</p>
                        <p class="text-xs text-gray-500 line-clamp-2">${img.description}</p>
                        <p class="text-xs text-gray-400 mt-2 break-all">Pad: .../${img.filename}</p>
                    </div>
                `;
                card.title = img.path; // Toon het volledige pad bij hover
                imageResults.appendChild(card);
            });
        }

        async function sendMessage() {
            const query = userInput.value.trim();
            if (!query) return;

            appendMessage('user', query);
            userInput.value = '';
            
            // Zet de knop uit tijdens verwerking
            document.getElementById('send-button').disabled = true;

            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ user_query: query })
                });

                const data = await response.json();
                
                if (data.error) {
                    appendMessage('bot', 'Fout: ' + data.error);
                } else {
                    // Toon de AI-gegenereerde tekst
                    appendMessage('bot', data.response_text);
                    // Toon de beelden
                    displayImages(data.found_images);
                }

            } catch (error) {
                appendMessage('bot', 'Er is een netwerk- of serverfout opgetreden.');
                console.error('Fetch error:', error);
            } finally {
                document.getElementById('send-button').disabled = false;
            }
        }

        userInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });
    </script>
</body>
</html>
""")

@app.route('/chat', methods=['POST'])
def chat_endpoint():
    """API-endpoint voor het verwerken van de chatberichten en het zoeken naar beelden."""
    global IMAGE_DATABASE

    data = request.get_json()
    user_query = data.get('user_query', '')

    if not user_query:
        return jsonify({"error": "Geen zoekterm opgegeven"}), 400

    try:
        # 1. Herstel de chat instantie uit de sessiegeschiedenis
        history_data = session.get('chat_history')
        if not history_data:
             if history_data == []:
                 return jsonify({"error": "Chatsysteem startfout: API-sleutel mogelijk onjuist of model niet bereikbaar."}), 500
             else:
                 return jsonify({"error": "Chatsysteem niet correct gestart. Laad de pagina opnieuw."}), 500
        
        # --- Deserialiseer de geschiedenis terug naar Content-objecten ---
        history_objects = deserialize_history(history_data)
        
        # De chat instantie wordt lokaal gecreëerd
        chat = genai.GenerativeModel(CHAT_MODEL_NAAM).start_chat(history=history_objects)

        # 2. Zoek naar relevante beelden (Embedding + Cosinusgelijkenis)
        query_embedding = get_query_embedding(user_query)
        
        if query_embedding is None:
            return jsonify({"error": "Kon de zoekterm niet omzetten naar een embedding. Controleer de API-sleutel en de modelnaam."}), 500
        
        found_matches = find_all_matches(query_embedding, IMAGE_DATABASE, SIMILARITY_THRESHOLD)

        # 3. Genereer het tekstuele antwoord en de beeldaanbevelingen
        response_data = generate_chat_response(user_query, found_matches, chat)
        
        # --- FIX: Sla de bijgewerkte geschiedenis OPNIEUW GESERIALISEERD op (met .history) ---
        session['chat_history'] = serialize_history(chat.history)

        # 4. Geef de resultaten terug
        return jsonify({
            "response_text": response_data["text"],
            "found_images": response_data["images"],
            "session_id": session.get('chat_id')
        })

    except Exception as e:
        print(f"Onverwachte fout in chat endpoint: {e}")
        return jsonify({"error": f"Er is een interne fout opgetreden: {str(e)}"}), 500

# --- 4. OPSTART LOGICA ---

# Laad de database met embeddings op het moment dat het script start
# Dit voorkomt herladen bij elk API-verzoek.
IMAGE_DATABASE = load_data_from_csv(INPUT_CSV)
if IMAGE_DATABASE is None:
    print("FATALE FOUT: Database niet geladen. Applicatie kan niet starten.")
    exit(1)
else:
    print(f"Database succesvol geladen met {len(IMAGE_DATABASE)} records.")

if __name__ == '__main__':
    # Start de Flask-webserver
    print("Webservice start. Ga naar http://127.0.0.1:5000 in uw browser.")
    # Gebruik use_reloader=False om dubbele initialisatie van de database te voorkomen
    app.run(debug=True, use_reloader=False)
