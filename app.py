import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load Trained Model Artifacts
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'disease_model.pkl')
ENCODER_PATH = os.path.join(os.path.dirname(__file__), 'label_encoder.pkl')

try:
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    print("Model and LabelEncoder loaded successfully.")
except Exception as e:
    print(f"Error loading model artifacts: {e}")
    model = None
    label_encoder = None

# Symptom Definitions & Metadata (132 Kaggle symptoms)
SYMPTOMS = [
    {
        "id": "itching",
        "name": "Itching",
        "category": "Dermatological"
    },
    {
        "id": "skin_rash",
        "name": "Skin Rash",
        "category": "Dermatological"
    },
    {
        "id": "nodal_skin_eruptions",
        "name": "Nodal Skin Eruptions",
        "category": "Dermatological"
    },
    {
        "id": "continuous_sneezing",
        "name": "Continuous Sneezing",
        "category": "Respiratory"
    },
    {
        "id": "shivering",
        "name": "Shivering",
        "category": "General Systemic"
    },
    {
        "id": "chills",
        "name": "Chills",
        "category": "General Systemic"
    },
    {
        "id": "joint_pain",
        "name": "Joint Pain",
        "category": "Musculoskeletal"
    },
    {
        "id": "stomach_pain",
        "name": "Stomach Pain",
        "category": "Gastrointestinal"
    },
    {
        "id": "acidity",
        "name": "Acidity",
        "category": "Gastrointestinal"
    },
    {
        "id": "ulcers_on_tongue",
        "name": "Ulcers On Tongue",
        "category": "Gastrointestinal"
    },
    {
        "id": "muscle_wasting",
        "name": "Muscle Wasting",
        "category": "Musculoskeletal"
    },
    {
        "id": "vomiting",
        "name": "Vomiting",
        "category": "Gastrointestinal"
    },
    {
        "id": "burning_micturition",
        "name": "Burning Micturition",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "spotting_ urination",
        "name": "Spotting  Urination",
        "category": "General Systemic"
    },
    {
        "id": "fatigue",
        "name": "Fatigue",
        "category": "General Systemic"
    },
    {
        "id": "weight_gain",
        "name": "Weight Gain",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "anxiety",
        "name": "Anxiety",
        "category": "General Systemic"
    },
    {
        "id": "cold_hands_and_feets",
        "name": "Cold Hands and Feets",
        "category": "General Systemic"
    },
    {
        "id": "mood_swings",
        "name": "Mood Swings",
        "category": "General Systemic"
    },
    {
        "id": "weight_loss",
        "name": "Weight Loss",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "restlessness",
        "name": "Restlessness",
        "category": "General Systemic"
    },
    {
        "id": "lethargy",
        "name": "Lethargy",
        "category": "General Systemic"
    },
    {
        "id": "patches_in_throat",
        "name": "Patches in Throat",
        "category": "Respiratory"
    },
    {
        "id": "irregular_sugar_level",
        "name": "Irregular Sugar Level",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "cough",
        "name": "Cough",
        "category": "Respiratory"
    },
    {
        "id": "high_fever",
        "name": "High Fever",
        "category": "General Systemic"
    },
    {
        "id": "sunken_eyes",
        "name": "Sunken Eyes",
        "category": "Neurological"
    },
    {
        "id": "breathlessness",
        "name": "Breathlessness",
        "category": "Respiratory"
    },
    {
        "id": "sweating",
        "name": "Sweating",
        "category": "General Systemic"
    },
    {
        "id": "dehydration",
        "name": "Dehydration",
        "category": "General Systemic"
    },
    {
        "id": "indigestion",
        "name": "indigestion",
        "category": "Gastrointestinal"
    },
    {
        "id": "headache",
        "name": "Headache",
        "category": "Neurological"
    },
    {
        "id": "yellowish_skin",
        "name": "Yellowish Skin",
        "category": "Dermatological"
    },
    {
        "id": "dark_urine",
        "name": "Dark Urine",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "nausea",
        "name": "Nausea",
        "category": "Gastrointestinal"
    },
    {
        "id": "loss_of_appetite",
        "name": "Loss of Appetite",
        "category": "General Systemic"
    },
    {
        "id": "pain_behind_the_eyes",
        "name": "Pain Behind The Eyes",
        "category": "Neurological"
    },
    {
        "id": "back_pain",
        "name": "Back Pain",
        "category": "Musculoskeletal"
    },
    {
        "id": "constipation",
        "name": "Constipation",
        "category": "Gastrointestinal"
    },
    {
        "id": "abdominal_pain",
        "name": "Abdominal Pain",
        "category": "General Systemic"
    },
    {
        "id": "diarrhoea",
        "name": "Diarrhoea",
        "category": "Gastrointestinal"
    },
    {
        "id": "mild_fever",
        "name": "Mild Fever",
        "category": "General Systemic"
    },
    {
        "id": "yellow_urine",
        "name": "Yellow Urine",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "yellowing_of_eyes",
        "name": "Yellowing of Eyes",
        "category": "Neurological"
    },
    {
        "id": "acute_liver_failure",
        "name": "Acute Liver Failure",
        "category": "General Systemic"
    },
    {
        "id": "fluid_overload",
        "name": "Fluid overload",
        "category": "General Systemic"
    },
    {
        "id": "swelling_of_stomach",
        "name": "Swelling of Stomach",
        "category": "Gastrointestinal"
    },
    {
        "id": "swelled_lymph_nodes",
        "name": "Swelled Lymph Nodes",
        "category": "General Systemic"
    },
    {
        "id": "malaise",
        "name": "Malaise",
        "category": "General Systemic"
    },
    {
        "id": "blurred_and_distorted_vision",
        "name": "Blurred and Distorted Vision",
        "category": "Neurological"
    },
    {
        "id": "phlegm",
        "name": "Phlegm",
        "category": "Respiratory"
    },
    {
        "id": "throat_irritation",
        "name": "Throat Irritation",
        "category": "Respiratory"
    },
    {
        "id": "redness_of_eyes",
        "name": "Redness of Eyes",
        "category": "Neurological"
    },
    {
        "id": "sinus_pressure",
        "name": "Sinus Pressure",
        "category": "Respiratory"
    },
    {
        "id": "runny_nose",
        "name": "Runny Nose",
        "category": "Respiratory"
    },
    {
        "id": "congestion",
        "name": "Congestion",
        "category": "Respiratory"
    },
    {
        "id": "chest_pain",
        "name": "Chest Pain",
        "category": "Respiratory"
    },
    {
        "id": "weakness_in_limbs",
        "name": "Weakness in Limbs",
        "category": "Musculoskeletal"
    },
    {
        "id": "fast_heart_rate",
        "name": "Fast Heart Rate",
        "category": "Cardiovascular"
    },
    {
        "id": "pain_during_bowel_movements",
        "name": "Pain During Bowel Movements",
        "category": "Gastrointestinal"
    },
    {
        "id": "pain_in_anal_region",
        "name": "Pain in Anal Region",
        "category": "Gastrointestinal"
    },
    {
        "id": "bloody_stool",
        "name": "Bloody Stool",
        "category": "Gastrointestinal"
    },
    {
        "id": "irritation_in_anus",
        "name": "Irritation in Anus",
        "category": "Gastrointestinal"
    },
    {
        "id": "neck_pain",
        "name": "Neck Pain",
        "category": "Musculoskeletal"
    },
    {
        "id": "dizziness",
        "name": "Dizziness",
        "category": "Neurological"
    },
    {
        "id": "cramps",
        "name": "Cramps",
        "category": "Musculoskeletal"
    },
    {
        "id": "bruising",
        "name": "Bruising",
        "category": "General Systemic"
    },
    {
        "id": "obesity",
        "name": "Obesity",
        "category": "General Systemic"
    },
    {
        "id": "swollen_legs",
        "name": "Swollen Legs",
        "category": "General Systemic"
    },
    {
        "id": "swollen_blood_vessels",
        "name": "Swollen Blood Vessels",
        "category": "General Systemic"
    },
    {
        "id": "puffy_face_and_eyes",
        "name": "Puffy Face and Eyes",
        "category": "Neurological"
    },
    {
        "id": "enlarged_thyroid",
        "name": "Enlarged Thyroid",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "brittle_nails",
        "name": "Brittle Nails",
        "category": "Dermatological"
    },
    {
        "id": "swollen_extremeties",
        "name": "Swollen Extremeties",
        "category": "General Systemic"
    },
    {
        "id": "excessive_hunger",
        "name": "Excessive Hunger",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "extra_marital_contacts",
        "name": "Extra Marital Contacts",
        "category": "General Systemic"
    },
    {
        "id": "drying_and_tingling_lips",
        "name": "Drying and Tingling Lips",
        "category": "General Systemic"
    },
    {
        "id": "slurred_speech",
        "name": "Slurred Speech",
        "category": "Neurological"
    },
    {
        "id": "knee_pain",
        "name": "Knee Pain",
        "category": "Musculoskeletal"
    },
    {
        "id": "hip_joint_pain",
        "name": "Hip Joint Pain",
        "category": "Musculoskeletal"
    },
    {
        "id": "muscle_weakness",
        "name": "Muscle Weakness",
        "category": "Musculoskeletal"
    },
    {
        "id": "stiff_neck",
        "name": "Stiff Neck",
        "category": "Musculoskeletal"
    },
    {
        "id": "swelling_joints",
        "name": "Swelling Joints",
        "category": "Musculoskeletal"
    },
    {
        "id": "movement_stiffness",
        "name": "Movement Stiffness",
        "category": "Musculoskeletal"
    },
    {
        "id": "spinning_movements",
        "name": "Spinning Movements",
        "category": "Neurological"
    },
    {
        "id": "loss_of_balance",
        "name": "Loss of Balance",
        "category": "Neurological"
    },
    {
        "id": "unsteadiness",
        "name": "Unsteadiness",
        "category": "Neurological"
    },
    {
        "id": "weakness_of_one_body_side",
        "name": "Weakness of One Body Side",
        "category": "General Systemic"
    },
    {
        "id": "loss_of_smell",
        "name": "Loss of Smell",
        "category": "General Systemic"
    },
    {
        "id": "bladder_discomfort",
        "name": "Bladder Discomfort",
        "category": "General Systemic"
    },
    {
        "id": "foul_smell_of urine",
        "name": "Foul Smell of Urine",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "continuous_feel_of_urine",
        "name": "Continuous Feel of Urine",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "passage_of_gases",
        "name": "Passage of Gases",
        "category": "Gastrointestinal"
    },
    {
        "id": "internal_itching",
        "name": "internal Itching",
        "category": "Dermatological"
    },
    {
        "id": "toxic_look_(typhos)",
        "name": "Toxic Look (Typhos)",
        "category": "General Systemic"
    },
    {
        "id": "depression",
        "name": "Depression",
        "category": "General Systemic"
    },
    {
        "id": "irritability",
        "name": "Irritability",
        "category": "General Systemic"
    },
    {
        "id": "muscle_pain",
        "name": "Muscle Pain",
        "category": "Musculoskeletal"
    },
    {
        "id": "altered_sensorium",
        "name": "Altered Sensorium",
        "category": "Neurological"
    },
    {
        "id": "red_spots_over_body",
        "name": "Red Spots over Body",
        "category": "General Systemic"
    },
    {
        "id": "belly_pain",
        "name": "Belly Pain",
        "category": "Gastrointestinal"
    },
    {
        "id": "abnormal_menstruation",
        "name": "Abnormal Menstruation",
        "category": "General Systemic"
    },
    {
        "id": "dischromic _patches",
        "name": "Dischromic  Patches",
        "category": "Dermatological"
    },
    {
        "id": "watering_from_eyes",
        "name": "Watering from Eyes",
        "category": "Neurological"
    },
    {
        "id": "increased_appetite",
        "name": "increased Appetite",
        "category": "General Systemic"
    },
    {
        "id": "polyuria",
        "name": "Polyuria",
        "category": "Metabolic & Urinary"
    },
    {
        "id": "family_history",
        "name": "Family History",
        "category": "General Systemic"
    },
    {
        "id": "mucoid_sputum",
        "name": "Mucoid Sputum",
        "category": "Respiratory"
    },
    {
        "id": "rusty_sputum",
        "name": "Rusty Sputum",
        "category": "Respiratory"
    },
    {
        "id": "lack_of_concentration",
        "name": "Lack of Concentration",
        "category": "Neurological"
    },
    {
        "id": "visual_disturbances",
        "name": "Visual Disturbances",
        "category": "General Systemic"
    },
    {
        "id": "receiving_blood_transfusion",
        "name": "Receiving Blood Transfusion",
        "category": "General Systemic"
    },
    {
        "id": "receiving_unsterile_injections",
        "name": "Receiving Unsterile injections",
        "category": "General Systemic"
    },
    {
        "id": "coma",
        "name": "Coma",
        "category": "Neurological"
    },
    {
        "id": "stomach_bleeding",
        "name": "Stomach Bleeding",
        "category": "Gastrointestinal"
    },
    {
        "id": "distention_of_abdomen",
        "name": "Distention of Abdomen",
        "category": "General Systemic"
    },
    {
        "id": "history_of_alcohol_consumption",
        "name": "History of Alcohol Consumption",
        "category": "General Systemic"
    },
    {
        "id": "fluid_overload.1",
        "name": "Fluid overload 1",
        "category": "General Systemic"
    },
    {
        "id": "blood_in_sputum",
        "name": "Blood in Sputum",
        "category": "Respiratory"
    },
    {
        "id": "prominent_veins_on_calf",
        "name": "Prominent Veins On Calf",
        "category": "Cardiovascular"
    },
    {
        "id": "palpitations",
        "name": "Palpitations",
        "category": "Cardiovascular"
    },
    {
        "id": "painful_walking",
        "name": "Painful Walking",
        "category": "Musculoskeletal"
    },
    {
        "id": "pus_filled_pimples",
        "name": "Pus Filled Pimples",
        "category": "Dermatological"
    },
    {
        "id": "blackheads",
        "name": "Blackheads",
        "category": "Dermatological"
    },
    {
        "id": "scurring",
        "name": "Scurring",
        "category": "Dermatological"
    },
    {
        "id": "skin_peeling",
        "name": "Skin Peeling",
        "category": "Dermatological"
    },
    {
        "id": "silver_like_dusting",
        "name": "Silver Like Dusting",
        "category": "Dermatological"
    },
    {
        "id": "small_dents_in_nails",
        "name": "Small Dents in Nails",
        "category": "Dermatological"
    },
    {
        "id": "inflammatory_nails",
        "name": "inflammatory Nails",
        "category": "Dermatological"
    },
    {
        "id": "blister",
        "name": "Blister",
        "category": "Dermatological"
    },
    {
        "id": "red_sore_around_nose",
        "name": "Red Sore Around Nose",
        "category": "General Systemic"
    },
    {
        "id": "yellow_crust_ooze",
        "name": "Yellow Crust Ooze",
        "category": "General Systemic"
    }
]

# Disease Information & Medical Precautions & Medicines Database (41 Diseases)
DISEASE_INFO = {
    "(vertigo) Paroymsal  Positional Vertigo": {
        "risk_level": "Moderate",
        "description": "Benign Paroxysmal Positional Vertigo (BPPV) causes brief episodes of mild to intense dizziness triggered by specific changes in head position.",
        "precautions": [
            "Perform Canalith repositioning maneuvers (Epley maneuver).",
            "Avoid sudden head movements.",
            "Sit down immediately when feeling dizzy to prevent falls.",
            "Consult an ENT or neurologist."
        ],
        "medicines": [
            {
                "name": "Stugeron 25mg Tablet",
                "composition": "Cinnarizine (25mg)",
                "type": "Rx",
                "note": "Helps control balance disorders and vertigo episodes under physician advice."
            },
            {
                "name": "Vertin 16mg Tablet",
                "composition": "Betahistine (16mg)",
                "type": "Rx",
                "note": "Improves inner ear blood flow to reduce dizziness."
            }
        ]
    },
    "AIDS": {
        "risk_level": "High",
        "description": "Acquired Immunodeficiency Syndrome is a chronic, potentially life-threatening condition caused by the Human Immunodeficiency Virus (HIV).",
        "precautions": [
            "Strictly adhere to Antiretroviral Therapy (ART).",
            "Prevent opportunistic infections with medical guidance.",
            "Maintain proper hygiene and balanced nutrition.",
            "Consult an infectious disease specialist regularly."
        ],
        "medicines": [
            {
                "name": "Viropil Tablet",
                "composition": "Dolutegravir (50mg) + Lamivudine (300mg) + Tenofovir (300mg)",
                "type": "Rx",
                "note": "First-line Antiretroviral Therapy (ART) regimen under specialist care."
            },
            {
                "name": "Multivitamin & Zinc Cap",
                "composition": "Essential Vitamins + Minerals",
                "type": "OTC",
                "note": "Nutritional immune support supplement."
            }
        ]
    },
    "Acne": {
        "risk_level": "Low",
        "description": "A skin condition that occurs when hair follicles become clogged with oil and dead skin cells, leading to pimples, blackheads, and inflammation.",
        "precautions": [
            "Wash face twice daily with a gentle non-comedogenic cleanser.",
            "Avoid picking or squeezing acne lesions.",
            "Use topical benzoyl peroxide or salicylic acid.",
            "Consult a dermatologist for severe breakouts."
        ],
        "medicines": [
            {
                "name": "Clinka Gel 1%",
                "composition": "Clindamycin (1% w/w)",
                "type": "Rx",
                "note": "Topical antibiotic for inflammatory acne lesions."
            },
            {
                "name": "Sebogel Gel",
                "composition": "Salicylic Acid (2%) + Nicotinamide (6%)",
                "type": "OTC",
                "note": "Exfoliates clogged pores and reduces inflammation."
            }
        ]
    },
    "Alcoholic hepatitis": {
        "risk_level": "High",
        "description": "Inflammation of the liver caused by heavy alcohol consumption, leading to jaundice, liver swelling, and potential scarring.",
        "precautions": [
            "Completely stop alcohol consumption immediately.",
            "Maintain a high-protein, nutrient-dense diet.",
            "Monitor liver enzymes and bilirubin levels.",
            "Seek care from a gastroenterologist or hepatologist."
        ],
        "medicines": [
            {
                "name": "Hepamerz Granules",
                "composition": "L-Ornithine L-Aspartate (3g)",
                "type": "Rx",
                "note": "Supports liver detoxification and ammonia clearance."
            },
            {
                "name": "Udiliv 300mg Tablet",
                "composition": "Ursodeoxycholic Acid (300mg)",
                "type": "Rx",
                "note": "Helps protect liver cells and improve bile flow."
            }
        ]
    },
    "Allergy": {
        "risk_level": "Low",
        "description": "An immune response to foreign substances (allergens) like pollen, dust mites, or food.",
        "precautions": [
            "Identify and avoid allergen exposure.",
            "Use oral antihistamines or nasal corticosteroid sprays.",
            "Keep living spaces dust-free with HEPA filters.",
            "Consult an allergist for immunotherapy options."
        ],
        "medicines": [
            {
                "name": "Allegra 120mg Tablet",
                "composition": "Fexofenadine (120mg)",
                "type": "OTC",
                "note": "Non-drowsy 24-hour relief from sneezing, runny nose, and itching."
            },
            {
                "name": "Avil 25mg Tablet",
                "composition": "Pheniramine Maleate (25mg)",
                "type": "OTC",
                "note": "Provides fast relief for acute allergic skin reactions."
            }
        ]
    },
    "Arthritis": {
        "risk_level": "Low",
        "description": "Inflammation of one or more joints causing joint stiffness, pain, and reduced range of motion.",
        "precautions": [
            "Engage in low-impact joint exercises like swimming or walking.",
            "Apply warm compresses for stiffness and cold packs for acute pain.",
            "Maintain healthy body weight.",
            "Consult a rheumatologist."
        ],
        "medicines": [
            {
                "name": "Combiflam Tablet",
                "composition": "Ibuprofen (400mg) + Paracetamol (325mg)",
                "type": "OTC",
                "note": "Provides pain relief and reduces joint swelling."
            },
            {
                "name": "Volini Pain Gel",
                "composition": "Diclofenac (1.16% w/w) + Linseed Oil + Menthol",
                "type": "OTC",
                "note": "Topical pain relief gel for joint stiffness."
            }
        ]
    },
    "Bronchial Asthma": {
        "risk_level": "High",
        "description": "A condition in which your airways narrow, swell, and produce extra mucus, triggering breathing difficulty.",
        "precautions": [
            "Carry a quick-relief rescue inhaler at all times.",
            "Avoid triggers such as cold air, smoke, and air pollution.",
            "Follow an individualized Asthma Action Plan.",
            "Seek emergency care for severe breathing difficulty."
        ],
        "medicines": [
            {
                "name": "Asthalin 100mcg Inhaler",
                "composition": "Salbutamol / Albuterol (100mcg)",
                "type": "Rx",
                "note": "Fast-acting rescue bronchodilator for acute asthma attack."
            },
            {
                "name": "Budecort 200 Inhaler",
                "composition": "Budesonide (200mcg)",
                "type": "Rx",
                "note": "Preventive anti-inflammatory corticosteroid inhaler."
            }
        ]
    },
    "Cervical spondylosis": {
        "risk_level": "Moderate",
        "description": "Age-related wear and tear affecting the spinal disks in your neck, causing neck pain and stiffness.",
        "precautions": [
            "Maintain ergonomic posture during desk work.",
            "Perform gentle neck stretching and isometric exercises.",
            "Apply heat packs for neck muscle relaxation.",
            "Consult an orthopedist or physical therapist."
        ],
        "medicines": [
            {
                "name": "Myospaz Tablet",
                "composition": "Paracetamol (325mg) + Chlorzoxazone (250mg)",
                "type": "Rx",
                "note": "Relieves painful muscle spasms in the neck region."
            },
            {
                "name": "Volini Spray",
                "composition": "Diclofenac Spray",
                "type": "OTC",
                "note": "Topical pain relief spray for cervical stiffness."
            }
        ]
    },
    "Chicken pox": {
        "risk_level": "Moderate",
        "description": "A highly contagious viral infection caused by the Varicella-zoster virus, causing an itchy rash with fluid-filled blisters.",
        "precautions": [
            "Isolate at home until all blisters have crusted over.",
            "Apply calamine lotion to reduce intense itching.",
            "Avoid scratching to prevent secondary bacterial skin infections.",
            "Consult a doctor for antiviral medication if indicated."
        ],
        "medicines": [
            {
                "name": "Calamine Lotion",
                "composition": "Calamine + Zinc Oxide",
                "type": "OTC",
                "note": "Soothes intensely itchy skin lesions and blisters."
            },
            {
                "name": "Calpol 500mg Tablet",
                "composition": "Paracetamol (500mg)",
                "type": "OTC",
                "note": "Reduces fever and body pain accompanying rash."
            }
        ]
    },
    "Chronic cholestasis": {
        "risk_level": "High",
        "description": "A chronic condition characterized by impairment or cessation of bile flow from the liver.",
        "precautions": [
            "Monitor liver function tests and serum bile acid levels.",
            "Take prescribed fat-soluble vitamin supplements (A, D, E, K).",
            "Avoid alcohol and hepatotoxic medications.",
            "Consult a hepatologist."
        ],
        "medicines": [
            {
                "name": "Udiliv 300mg Tablet",
                "composition": "Ursodeoxycholic Acid (300mg)",
                "type": "Rx",
                "note": "Dissolves gallstones and improves hepatic bile secretion."
            },
            {
                "name": "Cholecalciferol Granules 60K",
                "composition": "Vitamin D3 (60,000 IU)",
                "type": "OTC",
                "note": "Fat-soluble vitamin replacement."
            }
        ]
    },
    "Common Cold": {
        "risk_level": "Low",
        "description": "A mild viral infection of the nose, throat, sinuses, and upper airways.",
        "precautions": [
            "Get plenty of rest and adequate fluid intake.",
            "Use saline nasal drops for nasal congestion.",
            "Gargle with warm salt water for sore throat.",
            "Practice frequent hand hygiene."
        ],
        "medicines": [
            {
                "name": "Ascoril LS Syrup",
                "composition": "Ambroxol (30mg) + Levosalbutamol (1mg)",
                "type": "OTC",
                "note": "Loosens chest mucus and clears cold cough."
            },
            {
                "name": "Dolo 650mg Tablet",
                "composition": "Paracetamol (650mg)",
                "type": "OTC",
                "note": "Relieves fever, sore throat pain, and headache."
            }
        ]
    },
    "Dengue": {
        "risk_level": "High",
        "description": "A mosquito-borne viral disease causing sudden high fever, severe body aches, and risk of severe bleeding.",
        "precautions": [
            "Get absolute bed rest and stay well hydrated with electrolyte fluids.",
            "Avoid NSAIDs (aspirin, ibuprofen) as they increase bleeding risk.",
            "Monitor blood platelet count continuously.",
            "Seek emergency hospital care if severe abdominal pain or bleeding occurs."
        ],
        "medicines": [
            {
                "name": "Dolo 650mg Tablet",
                "composition": "Paracetamol (650mg)",
                "type": "OTC",
                "note": "Controls high fever and body ache safely without bleeding risk."
            },
            {
                "name": "Electral ORS Powder",
                "composition": "Oral Rehydration Salts (ORS)",
                "type": "OTC",
                "note": "Prevents dehydration and maintains essential electrolyte balance."
            }
        ]
    },
    "Diabetes": {
        "risk_level": "High",
        "description": "A chronic metabolic disorder characterized by elevated levels of blood glucose.",
        "precautions": [
            "Monitor blood glucose levels regularly.",
            "Follow a low-glycemic, high-fiber dietary plan.",
            "Adhere strictly to prescribed oral antidiabetics or insulin.",
            "Schedule routine eye, kidney, and foot examinations."
        ],
        "medicines": [
            {
                "name": "Glycomet 500mg Tablet",
                "composition": "Metformin (500mg)",
                "type": "Rx",
                "note": "First-line blood glucose regulator for Type 2 Diabetes."
            },
            {
                "name": "Teneliglip M 500 Tablet",
                "composition": "Teneligliptin (20mg) + Metformin (500mg)",
                "type": "Rx",
                "note": "Dual combination therapy for glycemic control."
            }
        ]
    },
    "Dimorphic hemmorhoids(piles)": {
        "risk_level": "Moderate",
        "description": "Swollen veins in your lower rectum and anus causing rectal bleeding, pain, and itching during bowel movements.",
        "precautions": [
            "Increase dietary fiber intake and drink plenty of water.",
            "Take warm sitz baths for 15-20 minutes daily.",
            "Avoid straining during bowel movements.",
            "Consult a proctologist or general surgeon."
        ],
        "medicines": [
            {
                "name": "Anovate Cream",
                "composition": "Hydrocortisone + Phenylephrine + Lidocaine",
                "type": "OTC",
                "note": "Topical soothing cream for pain and rectal inflammation."
            },
            {
                "name": "Cremaffin Syrup",
                "composition": "Liquid Paraffin + Milk of Magnesia",
                "type": "OTC",
                "note": "Stool softener laxative to prevent straining."
            }
        ]
    },
    "Drug Reaction": {
        "risk_level": "High",
        "description": "An adverse immune or toxic reaction caused by a medication, ranging from mild rashes to severe systemic reactions.",
        "precautions": [
            "Discontinue suspect medication immediately under medical advice.",
            "Seek urgent medical evaluation.",
            "Inform healthcare providers of known drug allergies.",
            "Take prescribed antihistamines or corticosteroids."
        ],
        "medicines": [
            {
                "name": "Allegra 180mg Tablet",
                "composition": "Fexofenadine (180mg)",
                "type": "OTC",
                "note": "High-potency antihistamine for drug-induced skin rashes."
            },
            {
                "name": "Dexona 4mg Tablet",
                "composition": "Dexamethasone (4mg)",
                "type": "Rx",
                "note": "Potent corticosteroid for severe systemic allergic reactions under supervision."
            }
        ]
    },
    "Fungal infection": {
        "risk_level": "Low",
        "description": "A superficial fungal infection of skin or nails causing redness, scaling, and itching.",
        "precautions": [
            "Keep affected skin clean, dry, and cool.",
            "Apply topical antifungal creams as prescribed.",
            "Avoid sharing towels, clothing, or personal items.",
            "Wear breathable cotton clothing."
        ],
        "medicines": [
            {
                "name": "Candid Dusting Powder",
                "composition": "Clotrimazole (1% w/w)",
                "type": "OTC",
                "note": "Antifungal powder to treat and prevent skin ringworm & rash."
            },
            {
                "name": "Itaspor 100 Capsule",
                "composition": "Itraconazole (100mg)",
                "type": "Rx",
                "note": "Oral systemic antifungal agent for persistent infections."
            }
        ]
    },
    "GERD": {
        "risk_level": "Moderate",
        "description": "Gastroesophageal Reflux Disease occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach.",
        "precautions": [
            "Eat smaller, more frequent meals and avoid late-night dining.",
            "Avoid trigger foods like caffeine, chocolate, spicy, and fatty items.",
            "Elevate the head of your bed during sleep.",
            "Consult a gastroenterologist."
        ],
        "medicines": [
            {
                "name": "Pantocid 40mg Tablet",
                "composition": "Pantoprazole (40mg)",
                "type": "OTC",
                "note": "Proton pump inhibitor that suppresses stomach acid production."
            },
            {
                "name": "Digene Gel Mint Syrup",
                "composition": "Magnesium Hydroxide + Aluminium Hydroxide + Simethicone",
                "type": "OTC",
                "note": "Fast antacid neutralizer for heartburn and stomach acidity."
            }
        ]
    },
    "Gastroenteritis": {
        "risk_level": "Moderate",
        "description": "An intestinal infection marked by watery diarrhea, abdominal cramps, nausea, and vomiting.",
        "precautions": [
            "Sip Oral Rehydration Solution (ORS) continuously.",
            "Eat bland, easy-to-digest foods (bananas, rice, toast).",
            "Avoid dairy, alcohol, and spicy foods.",
            "Seek medical care if severe dehydration develops."
        ],
        "medicines": [
            {
                "name": "Electral ORS Powder",
                "composition": "Oral Rehydration Salts (Sodium + Potassium + Glucose)",
                "type": "OTC",
                "note": "Essential hydration therapy to replace lost fluids."
            },
            {
                "name": "Sporlac Sachet",
                "composition": "Lactic Acid Bacillus Probiotic",
                "type": "OTC",
                "note": "Restores healthy intestinal flora after stomach flu."
            }
        ]
    },
    "Heart attack": {
        "risk_level": "High",
        "description": "A medical emergency occurring when blood flow to a part of the heart muscle is severely blocked.",
        "precautions": [
            "CALL EMERGENCY AMBULANCE SERVICES IMMEDIATELY.",
            "Chew aspirin if instructed by emergency dispatchers.",
            "Remain calm and sit down while awaiting paramedics.",
            "Undergo immediate hospital cardiac care."
        ],
        "medicines": [
            {
                "name": "Ecosprin 75mg Tablet",
                "composition": "Aspirin / Acetylsalicylic Acid (75mg)",
                "type": "Rx",
                "note": "Antiplatelet blood thinner to prevent blood clots in emergency setting."
            },
            {
                "name": "Sorbitrate 5mg Tablet",
                "composition": "Isosorbide Dinitrate (5mg)",
                "type": "Rx",
                "note": "Sublingual vasodilator for chest pain under medical supervision."
            }
        ]
    },
    "Hepatitis B": {
        "risk_level": "High",
        "description": "A viral liver infection caused by the Hepatitis B virus, transmitted through blood or bodily fluids.",
        "precautions": [
            "Consult a hepatologist for antiviral evaluation.",
            "Avoid alcohol and hepatotoxic substances completely.",
            "Ensure family members and close contacts are vaccinated.",
            "Practice safe blood and fluid hygiene."
        ],
        "medicines": [
            {
                "name": "Entavir 0.5mg Tablet",
                "composition": "Entecavir (0.5mg)",
                "type": "Rx",
                "note": "Antiviral drug to suppress Hepatitis B replication."
            },
            {
                "name": "Hepamerz Tablet",
                "composition": "L-Ornithine L-Aspartate",
                "type": "Rx",
                "note": "Liver protective amino acid supplement."
            }
        ]
    },
    "Hepatitis C": {
        "risk_level": "High",
        "description": "A viral liver disease caused by Hepatitis C virus, which can lead to chronic liver cirrhosis and cancer.",
        "precautions": [
            "Undergo direct-acting antiviral (DAA) therapy under specialist care.",
            "Avoid alcohol completely.",
            "Monitor liver enzymes and ultrasound regularly.",
            "Do not share razors, needles, or personal hygiene items."
        ],
        "medicines": [
            {
                "name": "SoviHep Tablet",
                "composition": "Sofosbuvir (400mg)",
                "type": "Rx",
                "note": "Direct-acting antiviral for Hepatitis C cure under specialist guidance."
            },
            {
                "name": "Udiliv 300 Tablet",
                "composition": "Ursodeoxycholic Acid",
                "type": "Rx",
                "note": "Supports liver cell preservation."
            }
        ]
    },
    "Hepatitis D": {
        "risk_level": "High",
        "description": "A serious liver infection occurring only as a co-infection or superinfection alongside Hepatitis B.",
        "precautions": [
            "Seek specialized hepatology care.",
            "Avoid alcohol and liver-toxic drugs.",
            "Monitor liver function regularly.",
            "Adhere strictly to medical therapy."
        ],
        "medicines": [
            {
                "name": "PegiHep Injection",
                "composition": "Peginterferon Alfa-2b",
                "type": "Rx",
                "note": "Specialized antiviral therapy administered by specialist."
            },
            {
                "name": "Multivitamin Drops",
                "composition": "Vitamins B-Complex & C",
                "type": "OTC",
                "note": "General supportive nutrition."
            }
        ]
    },
    "Hepatitis E": {
        "risk_level": "High",
        "description": "A waterborne viral liver infection transmitted via contaminated drinking water.",
        "precautions": [
            "Drink only boiled or purified water.",
            "Maintain strict hand hygiene and food safety.",
            "Rest adequately and avoid alcohol.",
            "Seek urgent care if pregnant or jaundice worsens."
        ],
        "medicines": [
            {
                "name": "Electral ORS Powder",
                "composition": "Oral Rehydration Electrolytes",
                "type": "OTC",
                "note": "Hydration therapy for recovery."
            },
            {
                "name": "Liv 52 Syrup",
                "composition": "Herbal Hepatoprotective Extract",
                "type": "OTC",
                "note": "Supportive care for liver function."
            }
        ]
    },
    "Hypertension": {
        "risk_level": "High",
        "description": "A common condition in which the long-term force of the blood against your artery walls is high enough to cause health problems.",
        "precautions": [
            "Monitor blood pressure regularly and keep a log.",
            "Reduce dietary sodium (salt) intake.",
            "Engage in regular aerobic exercise.",
            "Take prescribed antihypertensive medications daily."
        ],
        "medicines": [
            {
                "name": "Telma 40mg Tablet",
                "composition": "Telmisartan (40mg)",
                "type": "Rx",
                "note": "Angiotensin receptor blocker to lower high blood pressure."
            },
            {
                "name": "Amlokind 5mg Tablet",
                "composition": "Amlodipine (5mg)",
                "type": "Rx",
                "note": "Calcium channel blocker for arterial relaxation."
            }
        ]
    },
    "Hyperthyroidism": {
        "risk_level": "Moderate",
        "description": "A condition in which your thyroid gland produces too much of the hormone thyroxine, accelerating metabolism.",
        "precautions": [
            "Consult an endocrinologist for antithyroid medications or beta-blockers.",
            "Monitor thyroid function tests (TSH, Free T3, Free T4).",
            "Avoid excessive iodine intake.",
            "Stay hydrated and manage stress."
        ],
        "medicines": [
            {
                "name": "Neomercazole 5mg Tablet",
                "composition": "Carbimazole (5mg)",
                "type": "Rx",
                "note": "Antithyroid medication to decrease thyroid hormone synthesis."
            },
            {
                "name": "Inderal 10mg Tablet",
                "composition": "Propranolol (10mg)",
                "type": "Rx",
                "note": "Controls rapid heart rate and tremors."
            }
        ]
    },
    "Hypoglycemia": {
        "risk_level": "High",
        "description": "A condition in which your blood sugar (glucose) level is abnormally low, requiring prompt treatment.",
        "precautions": [
            "Consume 15-20 grams of fast-acting carbohydrates (fruit juice, glucose tablets) immediately.",
            "Recheck blood sugar after 15 minutes.",
            "Carry glucose candies or emergency kit.",
            "Consult doctor to adjust antidiabetic dosage."
        ],
        "medicines": [
            {
                "name": "Glucose D Powder",
                "composition": "Dextrose Monohydrate",
                "type": "OTC",
                "note": "Instant fast-acting oral glucose to raise blood sugar urgently."
            },
            {
                "name": "Glucagon Emergency Kit",
                "composition": "Glucagon Injection (1mg)",
                "type": "Rx",
                "note": "Emergency injection for severe hypoglycemia with unconsciousness."
            }
        ]
    },
    "Hypothyroidism": {
        "risk_level": "Moderate",
        "description": "Underactive thyroid gland where the body doesn't produce enough essential thyroid hormones.",
        "precautions": [
            "Take levothyroxine thyroid hormone replacement daily on an empty stomach.",
            "Monitor TSH levels periodically.",
            "Eat a nutrient-dense balanced diet.",
            "Consult an endocrinologist."
        ],
        "medicines": [
            {
                "name": "Thyronorm 50mcg Tablet",
                "composition": "Thyroxine Sodium / Levothyroxine (50mcg)",
                "type": "Rx",
                "note": "Synthetic thyroid hormone replacement taken daily on empty stomach."
            }
        ]
    },
    "Impetigo": {
        "risk_level": "Low",
        "description": "A contagious bacterial skin infection causing honey-colored crusted sores around the nose and mouth.",
        "precautions": [
            "Apply prescribed topical antibiotic ointment.",
            "Gently wash sores with warm soapy water and pat dry.",
            "Do not share towels, washcloths, or bed linen.",
            "Keep fingernails trimmed short."
        ],
        "medicines": [
            {
                "name": "Bactroban Ointment",
                "composition": "Mupirocin (2% w/w)",
                "type": "Rx",
                "note": "Topical antibiotic ointment for superficial bacterial crusted sores."
            },
            {
                "name": "Ceticad 10mg Tablet",
                "composition": "Cetirizine (10mg)",
                "type": "OTC",
                "note": "Reduces itching around sores."
            }
        ]
    },
    "Jaundice": {
        "risk_level": "High",
        "description": "A condition causing yellowing of skin and eyes due to elevated bilirubin levels in the blood.",
        "precautions": [
            "Consult a doctor urgently to determine underlying liver/gallbladder cause.",
            "Avoid alcohol and fatty foods completely.",
            "Drink plenty of water and rest.",
            "Monitor liver enzyme panel."
        ],
        "medicines": [
            {
                "name": "Udiliv 300 Tablet",
                "composition": "Ursodeoxycholic Acid (300mg)",
                "type": "Rx",
                "note": "Helps clear bile stasis and reduce elevated bilirubin."
            },
            {
                "name": "Electral ORS Powder",
                "composition": "Electrolytes + Glucose",
                "type": "OTC",
                "note": "Maintains fluid hydration."
            }
        ]
    },
    "Malaria": {
        "risk_level": "High",
        "description": "A dangerous mosquito-borne parasite infection causing recurring high fevers, chills, and anemia.",
        "precautions": [
            "Seek immediate medical diagnosis via blood smear / RDT.",
            "Complete full course of prescribed antimalarial treatment.",
            "Use insecticide-treated bed nets and repellents.",
            "Stay hydrated and rest."
        ],
        "medicines": [
            {
                "name": "Lumerax 80/480 Tablet",
                "composition": "Artemether (80mg) + Lumefantrine (480mg)",
                "type": "Rx",
                "note": "Artemisinin-based Combination Therapy (ACT) for Falciparum/Vivax Malaria."
            },
            {
                "name": "Dolo 650 Tablet",
                "composition": "Paracetamol (650mg)",
                "type": "OTC",
                "note": "Controls recurring high malarial fever chills."
            }
        ]
    },
    "Migraine": {
        "risk_level": "Moderate",
        "description": "A neurological condition causing severe pulsating headache, often with nausea and light sensitivity.",
        "precautions": [
            "Rest in a quiet, dark room during headache attacks.",
            "Apply cold compresses to forehead.",
            "Avoid personal triggers (stress, caffeine, bright lights).",
            "Take prescribed abortive or preventive migraine therapy."
        ],
        "medicines": [
            {
                "name": "Vasograin Tablet",
                "composition": "Ergotamine (1mg) + Caffeine (100mg) + Paracetamol (250mg)",
                "type": "Rx",
                "note": "Specific acute migraine attack relief medication."
            },
            {
                "name": "Naprosyn 500mg Tablet",
                "composition": "Naproxen (500mg)",
                "type": "OTC",
                "note": "Non-steroidal anti-inflammatory pain reliever for migraine throbbing."
            }
        ]
    },
    "Osteoarthristis": {
        "risk_level": "Low",
        "description": "Degenerative joint disease caused by breakdown of joint cartilage, leading to pain and joint stiffness.",
        "precautions": [
            "Perform joint-strengthening physical therapy exercises.",
            "Maintain healthy body weight to reduce joint load.",
            "Use supportive footwear or knee braces.",
            "Consult an orthopedist."
        ],
        "medicines": [
            {
                "name": "Cartigen Forte Tablet",
                "composition": "Glucosamine Sulfate (750mg) + Chondroitin (400mg)",
                "type": "OTC",
                "note": "Joint cartilage structural support supplement."
            },
            {
                "name": "Combiflam Tablet",
                "composition": "Ibuprofen + Paracetamol",
                "type": "OTC",
                "note": "Relieves weight-bearing joint pain."
            }
        ]
    },
    "Paralysis (brain hemorrhage)": {
        "risk_level": "High",
        "description": "Loss of muscle function caused by a stroke or bleeding in the brain, requiring emergency hospital intervention.",
        "precautions": [
            "SEEK EMERGENCY AMBULANCE CARE IMMEDIATELY.",
            "Do not give food or drink to avoid aspiration.",
            "Keep patient resting comfortably on their side.",
            "Undergo urgent neurological emergency treatment."
        ],
        "medicines": [
            {
                "name": "Citistar 500mg Tablet",
                "composition": "Citicoline (500mg)",
                "type": "Rx",
                "note": "Neuroprotective agent supporting post-stroke brain recovery under hospital care."
            },
            {
                "name": "Mannitol 20% Infusion",
                "composition": "Mannitol (20%)",
                "type": "Rx",
                "note": "Hospital intravenous osmotic diuretic to reduce brain swelling."
            }
        ]
    },
    "Peptic ulcer diseae": {
        "risk_level": "Moderate",
        "description": "Sores that develop on the inside lining of your stomach and upper small intestine causing burning stomach pain.",
        "precautions": [
            "Avoid NSAID pain relievers (ibuprofen, naproxen).",
            "Take prescribed proton pump inhibitors (PPIs) or H2 blockers.",
            "Avoid spicy foods, caffeine, and alcohol.",
            "Test for H. pylori bacterial infection."
        ],
        "medicines": [
            {
                "name": "Pantocid D SR Tablet",
                "composition": "Pantoprazole (40mg) + Domperidone (30mg)",
                "type": "Rx",
                "note": "Reduces stomach acid and prevents acid regurgitation."
            },
            {
                "name": "Sucrafil Suspension",
                "composition": "Sucralfate (1g/10ml)",
                "type": "OTC",
                "note": "Forms a protective mucosal barrier layer over stomach ulcers."
            }
        ]
    },
    "Pneumonia": {
        "risk_level": "High",
        "description": "An infection that inflames the air sacs in one or both lungs, filling them with fluid or pus.",
        "precautions": [
            "Seek urgent medical evaluation and chest diagnostic imaging.",
            "Complete full course of prescribed antibiotics or antivirals.",
            "Track oxygen saturation (SpO2) with pulse oximeter.",
            "Rest completely and drink fluids."
        ],
        "medicines": [
            {
                "name": "Augmentin 625 Duo Tablet",
                "composition": "Amoxicillin (500mg) + Clavulanic Acid (125mg)",
                "type": "Rx",
                "note": "Broad-spectrum antibacterial therapy for bacterial lung infection."
            },
            {
                "name": "Azithral 500mg Tablet",
                "composition": "Azithromycin (500mg)",
                "type": "Rx",
                "note": "Macrolide antibiotic for community-acquired pneumonia."
            }
        ]
    },
    "Psoriasis": {
        "risk_level": "Low",
        "description": "An autoimmune skin disease that causes skin cells to multiply too quickly, leading to silvery-scaled red patches.",
        "precautions": [
            "Keep skin well-moisturized with emollients.",
            "Use topical corticosteroids or vitamin D analogues as prescribed.",
            "Avoid skin trauma and stress triggers.",
            "Consult a dermatologist."
        ],
        "medicines": [
            {
                "name": "Derbinate Cream",
                "composition": "Clobetasol Propionate (0.05% w/w)",
                "type": "Rx",
                "note": "Potent topical corticosteroid for scaly psoriatic plaques."
            },
            {
                "name": "Moiz Soap / Emollient Lotion",
                "composition": "Liquid Paraffin + White Soft Paraffin",
                "type": "OTC",
                "note": "Intense hydrating skin moisturizer to prevent scaling."
            }
        ]
    },
    "Tuberculosis": {
        "risk_level": "High",
        "description": "A serious infectious bacterial disease caused by Mycobacterium tuberculosis affecting primarily the lungs.",
        "precautions": [
            "Strictly complete the 6-month Directly Observed Therapy (DOTS) antibiotic regimen.",
            "Wear a mask to prevent airborne transmission to others.",
            "Ensure good room ventilation.",
            "Undergo regular sputum test follow-ups."
        ],
        "medicines": [
            {
                "name": "Forecox FPS Tablet",
                "composition": "Rifampicin + Isoniazid + Pyrazinamide + Ethambutol",
                "type": "Rx",
                "note": "Standard 4-drug fixed dose combination for initial Tuberculosis treatment under DOTS protocol."
            },
            {
                "name": "Pyridoxine 50mg Tablet",
                "composition": "Vitamin B6 (50mg)",
                "type": "OTC",
                "note": "Prevents isoniazid-induced peripheral neuropathy."
            }
        ]
    },
    "Typhoid": {
        "risk_level": "High",
        "description": "A severe bacterial fever caused by Salmonella typhi, spread through contaminated food or water.",
        "precautions": [
            "Consult a physician for blood culture and targeted antibiotic therapy.",
            "Drink only boiled or purified water.",
            "Eat hot, hygienic freshly cooked meals.",
            "Maintain thorough hand hygiene."
        ],
        "medicines": [
            {
                "name": "Cefix 200mg Tablet",
                "composition": "Cefixime (200mg)",
                "type": "Rx",
                "note": "Oral 3rd generation cephalosporin antibiotic for Typhoid fever."
            },
            {
                "name": "Ciplox 500mg Tablet",
                "composition": "Ciprofloxacin (500mg)",
                "type": "Rx",
                "note": "Fluoroquinolone antibiotic for targeted bacterial eradication."
            }
        ]
    },
    "Urinary tract infection": {
        "risk_level": "Moderate",
        "description": "An infection in any part of the urinary system (kidneys, bladder, or urethra) causing burning urination.",
        "precautions": [
            "Drink plenty of water to help flush out bacteria.",
            "Complete prescribed course of oral antibiotics.",
            "Avoid urinary irritants like alcohol and caffeine.",
            "Practice proper personal hygiene."
        ],
        "medicines": [
            {
                "name": "Niftas 100mg Tablet",
                "composition": "Nitrofurantoin (100mg)",
                "type": "Rx",
                "note": "Targeted urinary antiseptic for acute cystitis / bladder infection."
            },
            {
                "name": "Cital Liquid",
                "composition": "Disodium Hydrogen Citrate (1.53g/5ml)",
                "type": "OTC",
                "note": "Systemic urinary alkalizer to relieve burning sensation during micturition."
            }
        ]
    },
    "Varicose veins": {
        "risk_level": "Low",
        "description": "Gnarled, enlarged veins, most commonly appearing in the legs and feet, caused by weak vein valves.",
        "precautions": [
            "Wear compression stockings as recommended.",
            "Elevate legs when sitting or resting.",
            "Avoid long periods of continuous standing or sitting.",
            "Exercise regularly to improve leg circulation."
        ],
        "medicines": [
            {
                "name": "Venusia Cream / Deemol Gel",
                "composition": "Heparin Sodium Gel",
                "type": "OTC",
                "note": "Topical gel to relieve leg heaviness and superficial vein discomfort."
            },
            {
                "name": "Venoruton 300 Tablet",
                "composition": "Oxerutins (300mg)",
                "type": "OTC",
                "note": "Flavonoid vein tonic to reduce leg swelling and venous insufficiency."
            }
        ]
    },
    "hepatitis A": {
        "risk_level": "Moderate",
        "description": "A highly contagious short-term liver infection caused by Hepatitis A virus through contaminated food/water.",
        "precautions": [
            "Rest adequately and maintain high fluid intake.",
            "Avoid alcohol and liver-stressing medications.",
            "Practice strict hand hygiene to prevent spreading.",
            "Consult doctor for supportive care."
        ],
        "medicines": [
            {
                "name": "Electral ORS Powder",
                "composition": "Oral Rehydration Electrolytes",
                "type": "OTC",
                "note": "Sustained hydration support during recovery."
            },
            {
                "name": "Liv 52 DS Tablet",
                "composition": "Hepatoprotective Herbal Extract",
                "type": "OTC",
                "note": "Supportive metabolic liver care."
            }
        ]
    }
}

@app.route('/')
def index():
    categories = {}
    for symptom in SYMPTOMS:
        cat = symptom["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(symptom)
    return render_template('index.html', symptoms=SYMPTOMS, categories=categories)

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    return jsonify({"status": "success", "symptoms": SYMPTOMS})

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or label_encoder is None:
        return jsonify({"status": "error", "message": "Model artifacts are not loaded."}), 500

    is_json = request.is_json or request.headers.get('Accept') == 'application/json'

    if request.is_json:
        data = request.get_json(silent=True) or {}
        selected_symptoms = data.get('symptoms', [])
    else:
        selected_symptoms = request.form.getlist('symptoms')
        if not selected_symptoms and 'symptoms' in request.form:
            raw_s = request.form.get('symptoms', '')
            selected_symptoms = [s.strip() for s in raw_s.split(',') if s.strip()]

    if isinstance(selected_symptoms, str):
        selected_symptoms = [s.strip() for s in selected_symptoms.split(',') if s.strip()]

    if not selected_symptoms:
        if is_json:
            return jsonify({
                "status": "error",
                "message": "No symptoms selected. Please select at least one symptom for evaluation."
            }), 400
        else:
            categories = {}
            for symptom in SYMPTOMS:
                cat = symptom["category"]
                if cat not in categories:
                    categories[cat] = []
                categories[cat].append(symptom)
            return render_template('index.html', symptoms=SYMPTOMS, categories=categories, error="Please select at least one symptom before analyzing.")

    # Build input feature vector in order of dataset columns
    feature_names = [s["id"] for s in SYMPTOMS]
    input_vector = [1 if feature in selected_symptoms else 0 for feature in feature_names]

    # Predict probabilities with feature names dataframe
    input_df = pd.DataFrame([input_vector], columns=feature_names)
    probabilities = model.predict_proba(input_df)[0]

    # Map probabilities to classes
    classes = label_encoder.classes_
    class_probs = list(zip(classes, probabilities))
    class_probs.sort(key=lambda x: x[1], reverse=True)

    top_disease, top_prob = class_probs[0]
    top_prob_percent = round(top_prob * 100, 1)

    info = DISEASE_INFO.get(top_disease, {
        "risk_level": "Moderate",
        "description": "No specific description available.",
        "precautions": ["Consult a medical professional for advice."],
        "medicines": []
    })

    # Differential diagnoses (Top 3 alternative potential conditions with >= 5.0% probability)
    differentials = []
    for dis, prob in class_probs[1:]:
        p_pct = round(prob * 100, 1)
        if p_pct >= 5.0:
            diff_info = DISEASE_INFO.get(dis, {})
            differentials.append({
                "disease": dis,
                "confidence": p_pct,
                "risk_level": diff_info.get("risk_level", "Moderate")
            })
            if len(differentials) >= 3:
                break

    matched_symptoms_info = [s for s in SYMPTOMS if s["id"] in selected_symptoms]

    if is_json:
        return jsonify({
            "status": "success",
            "prediction": {
                "disease": top_disease,
                "confidence": top_prob_percent,
                "risk_level": info["risk_level"],
                "description": info["description"],
                "precautions": info["precautions"],
                "medicines": info.get("medicines", [])
            },
            "differential_diagnoses": differentials,
            "matched_symptoms": matched_symptoms_info,
            "total_symptoms_selected": len(selected_symptoms)
        })
    else:
        return render_template(
            'result.html',
            prediction={
                "disease": top_disease,
                "confidence": top_prob_percent,
                "risk_level": info["risk_level"],
                "description": info["description"],
                "precautions": info["precautions"],
                "medicines": info.get("medicines", [])
            },
            differential_diagnoses=differentials,
            matched_symptoms=matched_symptoms_info,
            total_symptoms_selected=len(selected_symptoms)
        )

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Healthcare Diagnostic App on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
