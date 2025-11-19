import os
import csv
import google.generativeai as genai
from PIL import Image
import numpy as np
import io

# Configureer de API key via een omgevingsvariabele
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

# Initialiseer het model voor beeldherkenning
model = genai.GenerativeModel('gemini-flash-latest')

# Initialiseer het model voor het genereren van embeddings
EMBEDDING_MODEL_NAAM = 'models/embedding-001'

# De map waar je afbeeldingen zich bevinden (wordt recursief doorlopen)
images_folder = 'I:/.shortcut-targets-by-id/16xFKCixw-mjFYIpCRPYBkl1W4v0sKW7y/10 jaar Fluvia - NYfeest'

# Het CSV-bestand waar de resultaten worden opgeslagen
output_csv = 'afbeeldingen_beschrijvingen_embed.csv'

def get_image_description(image_object):
    """Genereert een tekstuele beschrijving van een afbeeldingsobject met brandweercontext."""
    try:
        # Aangepaste prompt: focus op brandweer, actie, materiaal, en setting
        prompt = "Geef een platte tekst beschrijving van deze afbeelding. De beschrijving is bedoeld voor de communicatieverantwoordelijke van een brandweerzone en moet nuttig zijn voor crisiscommunicatie. Focus op: type interventie (bv. brand, ongeval, redding), de zichtbare actie, gebruikt materiaal (bv. ladder, spuit), en het aantal aanwezige brandweerlieden. De beschrijving moet beknopt zijn en op één regel passen voor CSV-gebruik."
        response = model.generate_content([prompt, image_object])
        return response.text.strip()
    except Exception as e:
        return f"Kon geen beschrijving genereren: {e}"

def get_text_embedding(text):
    """Genereert een numerieke vector (embedding) van het tekstobject."""
    try:
        result = genai.embed_content(
            model='models/embedding-001',
            content=text,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        print(f"Kon geen embedding genereren: {e}")
        return None

def main():
    """Hoofdfunctie om door de map en alle subfolders te lopen en data te genereren."""
    
    # 1. Lees bestaande data in om te bepalen welke bestanden al verwerkt zijn
    processed_files = set()
    if os.path.exists(output_csv):
        try:
            with open(output_csv, 'r', newline='', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter=';')
                next(reader)  # Sla de header over
                for row in reader:
                    # De vierde kolom bevat het volledige pad (index 3)
                    if len(row) > 3:
                        processed_files.add(row[3])
            print(f"Bestaande CSV gevonden. {len(processed_files)} bestanden zijn al verwerkt.")
        except Exception as e:
            print(f"Fout bij het lezen van de bestaande CSV: {e}. Starten met een nieuwe CSV.")

    # 2. Open het CSV-bestand in 'append' modus ('a')
    with open(output_csv, 'a', newline='', encoding='utf-8') as csvfile:
        csv_writer = csv.writer(csvfile, delimiter=';')
        
        # Schrijf de header ALLEEN als het bestand nieuw is of de header nog niet bestaat
        if os.stat(output_csv).st_size == 0:
            csv_writer.writerow(['bestandsnaam', 'beschrijving', 'embedding', 'file_path'])

        # 3. Loop recursief door alle mappen en bestanden
        for root, dirs, files in os.walk(images_folder):
            for filename in files:
                # Controleer of het een JPG-bestand is
                if filename.lower().endswith(('.jpg', '.jpeg')):
                    file_path = os.path.join(root, filename)
                    
                    # 4. Sla verwerking over als het bestand al in de set zit
                    if file_path in processed_files:
                        continue
                    
                    print(f"Verwerkt nieuw bestand: {file_path}...")

                    try:
                        img = Image.open(file_path)

                        description = get_image_description(img)
                        embedding = get_text_embedding(description)

                        if embedding is not None:
                            # Schrijf alle vier de kolommen weg
                            csv_writer.writerow([filename, description, embedding, file_path])
                            print(f"Data opgeslagen voor: {file_path}")
                        else:
                            print(f"Overgeslagen: {file_path} vanwege een fout bij het genereren van de embedding.")

                    except Exception as e:
                        print(f"Fout bij het verwerken van {file_path}: {e}")

    print(f"\nAlle beschrijvingen en embeddings zijn nu bijgewerkt in {output_csv}.")

if __name__ == "__main__":
    main()
