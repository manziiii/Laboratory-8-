import pandas as pd
import nltk
import string
import unicodedata
import spacy
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import Counter
from nltk.corpus import stopwords

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('vader_lexicon')

nlp = spacy.load("en_core_web_sm")

articles = [
    "Manila, Philippines, October 3, 2025 — In less than 10 days, the Philippines has been hit by three major disasters, a destructive earthquake and two powerful tropical cyclones, leaving communities reeling and responders racing to assess the damage and save lives. On September 22, Tropical Cyclone Ragasa, locally known as Super Typhoon Nando, made landfall in a in the northernmost part of the country. Four days later, Tropical Cyclone Bualoi—locally known as Typhoon Opong—struck the country’s central region, battering communities with heavy rains and strong winds. Over the following days, the powerful storm crossed over multiple islands in the Philippines. According to the National Disaster Risk Reduction and Management Council (NDRRMC), the storm initially displaced more than 4 million people across 16 regions. Days later, on September 30, a 6.9-magnitude earthquake struck offshore near Cebu City, the country’s fifth-largest urban area. Over 3,000 aftershocks have rattled the region since. Initial reports put the death toll at 68, with extensive damage to homes and commercial infrastructure. Some 370,000 people have been affected and 77,000 are displaced, according to the Department of Social Welfare and Development, with many sleeping in open fields or by the roadside for fear of aftershocks. These three destructive, back-to-back emergencies, show how disaster-prone our country is. Our hearts go out to the almost 5 million people affected. As we and our partners begin to provide assistance in the aftermath of Ragasa and Bualoi, we are now also assessing and mobilizing to respond to this week’s earthquake”, said Reiza S. Dejito, Country Director of CARE Philippines. In the Philippines, CARE responds to emergencies like these directly and with the help of partners who comprise the Humanitarian Partnership Platform, a national network of local organizations convened by CARE, and the ACCESS Project (A European Union humanitarian project implemented by a consortium of 14 organizations). CARE Philippines, in coordination with local partners, has begun delivering life-saving assistance to communities hit hardest by these emergencies. In typhoon-affected communities in Babuyan Islands, Emergency CARE Packages reached 250 households with essential supplies for shelter, clean water, hygiene, and cooking. As lead of the ACCESS Consortium, CARE has also supported over 3,500 households — more than 14,000 individuals — across affected regions with emergency shelter, food, hygiene kits, psychosocial support, and education materials. In response to the earthquake, CARE and its local partner CenVisNet have conducted rapid assessments and prepared emergency food packs for one of the remote communities impacted by this disaster. Plans are underway to roll out mental health and psychosocial support, including listening sessions, art therapy for children, and clinical assessments for referrals. Emergency CARE Packages are also being mobilized for 250 displaced households, while assessments continue in other affected municipalities. Our deepest thanks go to our partners and dedicated staff, many of whom have lived through these disasters themselves,” said Jessan Catre, Humanitarian, Disaster Resilience and Peacebuilding Coordinator of CARE Philippines. “They’ve been working tirelessly, day and night, to support their neighbours and communities. Their commitment and compassion continue to make a life-saving difference when it matters most.” Each year, multiple tropical cyclones and monsoons affect the Philippines, leading to recurrent flooding and disruptions to essential services. The impacts of these back-to-back, interacting hazards make recovery challenging for many communities, particularly those in geographically isolated and disadvantaged areas.",

    "DETROIT -- — Isaiah Stewart scored 17 points to lead a balanced scoring attack as the Detroit Pistons beat the Atlanta Hawks 142-115 on Friday night.Detroit, which has won five of six, had seven players in double figures and 12 with at least seven points, tying an NBA record held by the 2018-2019 Bucks and 2021-22 Spurs. Cade Cunningham had 15 points and seven assists. Jalen Johnson recorded his third straight triple-double, finishing with 19 points, 11 rebounds and 11 assists. It was his fifth triple-double of the season, breaking Bill Bridges' franchise record from 1969-70, and the seventh of his career, tying Mookie Blaylock's team record. Johnson also became the fifth NBA player to have 15 straight games with at least seven points, rebounds and assists, joining Oscar Robertson, Wilt Chamberlain, Nikola Jokic and Russell Westbrook. Nickeil Alexander-Walker scored 22 points for Atlanta, which has lost four of five. The Pistons led 69-60 at the half, but the margin could have been much larger if not for Alexander-Walker's 20 points. Detroit coach J.B. Bickerstaff used 11 players in the opening two quarters, and 10 of them scored. Detroit took control on both ends in the third quarter, outscoring the Hawks 35-19. The Pistons shot 58.3% (14 for 24) from the field and held Atlanta to 27.3% (6 for 22). Daniels, Johnson and Okongwu were the only Hawks players to score in the quarter — the rest of the team combined to go 0 for 9..",

    "LOS BAÑOS, Philippines — Flooded homes and submerged roads are now reshaping life in coastal and island communities in the Philippines, showing how a combination of hazards are influencing the way communities adapt and struggle to cope with climate change. In the central Philippines, island barangays — administrative units akin to villages — in Tubigon town might soon be submerged due to land subsidence, brought by a major earthquake in 2013. Meanwhile, Hagonoy town, about 50 kilometers (31 miles) north of Manila, has been suffering from persistent floodwaters due to land subsidence from excessive groundwater extraction, among other factors. Globally, around 40% of the population lives in coastal areas, according to the U.N. More than 850 million people live in low elevated coastal zones (LECZs) less than 10 meters (33 feet) above sea level, including more than 150 million living less than 5 m (16 ft) above sea level — mostly located in East and Southeast Asia, the U.N. Human Settlements Programme (UN-Habitat) reported. As sea levels continue to rise while some lands sink, coastal and island communities alike are left to adapt and live with the floodwaters. Between 2000 and 2019, an estimated 1.6 billion people were affected by different types of flooding, threatening infrastructure and disrupting basic services, according to the U.N. Office for Disaster Risk Reduction (UNDRR). In the Philippines, revelations of corruption linked to public-funded flood control infrastructure projects since July have sparked public outrage, prompting an anti-corruption movement and leading thousands to protest in the streets and demand accountability from the government.",
    ]


data = pd.DataFrame({"article": articles})

stop_words = set(stopwords.words("english"))

def normalize(text):
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))

def clean_text(text):
    text = normalize(text.lower())
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

data["cleaned"] = data["article"].apply(clean_text)

sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = sia.polarity_scores(text)
    if score["compound"] > 0.05:
        return "Positive"
    elif score["compound"] < -0.05:
        return "Negative"
    else:
        return "Neutral"

data["sentiment"] = data["article"].apply(get_sentiment)

all_words = " ".join(data["cleaned"])
word_freq = Counter(all_words.split())

print("\nTop 10 Words:")
print(word_freq.most_common(10))

wc = WordCloud(width=800, height=400, background_color="white").generate(all_words)

plt.figure(figsize=(10, 5))
plt.imshow(wc)
plt.axis("off")
plt.show()

def find_locations(text):
    found = set()
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ in ["GPE", "LOC"]:
            found.add(normalize(ent.text.lower()))
    return list(found)

data["places"] = data["article"].apply(find_locations)

for i in range(len(data)):
    print("\nARTICLE", i + 1)
    print("Cleaned Article:")
    print(data.loc[i, "cleaned"])
    print("Sentiment:", data.loc[i, "sentiment"])
    print("Locations:", data.loc[i, "places"])
