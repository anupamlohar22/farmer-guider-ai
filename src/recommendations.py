"""
Farmer Guider AI - Recommendation Engine

This module converts a predicted K-Means cluster into
human-readable agricultural guidance.

The recommendations are educational decision-support
suggestions based on the characteristics of each cluster.
"""


# ==================================================
# CLUSTER PROFILES
#
# These profiles were created from:
# 1. Cluster feature averages
# 2. Dominant crop composition
# 3. Relative soil and weather characteristics
#
# Crop labels were NOT used to train K-Means.
# ==================================================

CLUSTER_PROFILES = {

    0: {
        "name": "Pulse & Moderate-Rainfall Farming Zone",

        "description": (
            "This cluster mainly represents pulse-growing conditions "
            "with moderate phosphorus, relatively low potassium, "
            "slightly alkaline soil, and lower rainfall."
        ),

        "representative_crops": [
            "Mungbean",
            "Blackgram",
            "Lentil",
            "Mothbeans",
            "Papaya",
        ],

        "irrigation": (
            "Use controlled and moderate irrigation. Avoid prolonged "
            "waterlogging because many pulse crops perform better in "
            "well-drained soil. Check soil moisture before irrigation."
        ),

        "fertilizer": (
            "Avoid unnecessary nitrogen application for legume crops. "
            "Use soil-test-based phosphorus and potassium management, "
            "and consider organic compost to maintain nutrient balance."
        ),

        "soil_management": (
            "Maintain good drainage and add organic matter regularly. "
            "Because the average soil is slightly alkaline, monitor pH "
            "and avoid excessive liming."
        ),
    },


    1: {
        "name": "High-Rainfall Productive Farming Zone",

        "description": (
            "This cluster represents relatively high nitrogen levels "
            "and very high rainfall conditions. Rice, jute, coffee, "
            "and papaya are strongly represented."
        ),

        "representative_crops": [
            "Rice",
            "Jute",
            "Coffee",
            "Papaya",
            "Pigeonpeas",
        ],

        "irrigation": (
            "Natural rainfall may provide a large part of crop water "
            "requirements. Prioritize drainage, field channels, and "
            "water management to reduce waterlogging during heavy rain."
        ),

        "fertilizer": (
            "Heavy rainfall can increase nutrient losses through "
            "leaching. Prefer split fertilizer applications and use "
            "soil testing before additional nitrogen application."
        ),

        "soil_management": (
            "Improve drainage and reduce soil erosion using field "
            "bunds, mulch, cover crops, or other locally appropriate "
            "conservation practices."
        ),
    },


    2: {
        "name": "High-Nitrogen Intensive Farming Zone",

        "description": (
            "This is the largest cluster and represents high-nitrogen "
            "conditions with moderate rainfall. Banana, watermelon, "
            "muskmelon, cotton, and maize are strongly represented."
        ),

        "representative_crops": [
            "Banana",
            "Watermelon",
            "Muskmelon",
            "Cotton",
            "Maize",
        ],

        "irrigation": (
            "Use crop-specific irrigation scheduling and monitor soil "
            "moisture. Drip irrigation can improve water-use efficiency "
            "for suitable fruit and vegetable crops."
        ),

        "fertilizer": (
            "Nitrogen levels are already relatively high in this "
            "cluster. Avoid excessive nitrogen fertilizer and use "
            "balanced nutrient management based on soil-test results."
        ),

        "soil_management": (
            "Maintain organic matter, rotate crops where practical, "
            "and monitor soil structure because intensive cultivation "
            "can gradually reduce soil quality."
        ),
    },


    3: {
        "name": "High-Potassium Fruit Farming Zone",

        "description": (
            "This cluster has extremely high potassium and phosphorus "
            "levels compared with other groups. Grapes and apples are "
            "the dominant representative crops."
        ),

        "representative_crops": [
            "Grapes",
            "Apple",
        ],

        "irrigation": (
            "Use precise irrigation scheduling and avoid unnecessary "
            "overwatering. Drip irrigation is useful where suitable "
            "because fruit crops benefit from controlled soil moisture."
        ),

        "fertilizer": (
            "Potassium and phosphorus levels are already very high. "
            "Do not apply additional fertilizer blindly. Use soil and "
            "plant-tissue testing before nutrient application."
        ),

        "soil_management": (
            "Add organic matter and maintain good drainage. Monitor "
            "soil acidity because this cluster has a lower average pH "
            "than several other farming groups."
        ),
    },


    4: {
        "name": "Humid Orchard & Plantation Farming Zone",

        "description": (
            "This cluster represents lower nitrogen, phosphorus, and "
            "potassium conditions with substantial rainfall. "
            "Pomegranate, coconut, and orange dominate this group."
        ),

        "representative_crops": [
            "Pomegranate",
            "Coconut",
            "Orange",
            "Papaya",
        ],

        "irrigation": (
            "Adjust irrigation according to rainfall and crop growth "
            "stage. Use drainage management during wet periods and "
            "avoid unnecessary irrigation when soil moisture is high."
        ),

        "fertilizer": (
            "The average macronutrient levels are relatively low. Use "
            "soil-test-based balanced fertilization and supplement soil "
            "organic matter with compost or well-decomposed manure."
        ),

        "soil_management": (
            "Use mulching and organic matter to conserve moisture and "
            "improve soil structure. Maintain drainage around perennial "
            "and orchard crops."
        ),
    },


    5: {
        "name": "Cooler Pulse Farming Zone",

        "description": (
            "This cluster contains moderate phosphorus and potassium "
            "conditions and is strongly associated with chickpea and "
            "kidney bean farming environments."
        ),

        "representative_crops": [
            "Chickpea",
            "Kidneybeans",
            "Pigeonpeas",
            "Lentil",
        ],

        "irrigation": (
            "Use light to moderate irrigation based on soil moisture. "
            "Avoid standing water and excessive irrigation, especially "
            "for pulse crops that require well-drained root zones."
        ),

        "fertilizer": (
            "Use phosphorus and potassium according to soil-test "
            "recommendations. Avoid excessive nitrogen application "
            "for legumes and consider suitable biological inoculants "
            "where recommended by local agricultural experts."
        ),

        "soil_management": (
            "Maintain loose, well-drained soil and incorporate organic "
            "matter. Use crop rotation to support long-term soil health."
        ),
    },


    6: {
        "name": "Acidic Warm-Climate Farming Zone",

        "description": (
            "This cluster has the lowest average soil pH among the "
            "seven groups and includes mango, pigeonpeas, and "
            "mothbeans as dominant representative crops."
        ),

        "representative_crops": [
            "Mango",
            "Pigeonpeas",
            "Mothbeans",
            "Lentil",
        ],

        "irrigation": (
            "Use moderate irrigation and adjust scheduling according "
            "to rainfall and soil moisture. Avoid prolonged saturation "
            "of the crop root zone."
        ),

        "fertilizer": (
            "Use soil-test-based fertilizer application because acidic "
            "conditions can affect nutrient availability. Avoid adding "
            "fertilizers without considering current soil pH."
        ),

        "soil_management": (
            "Monitor soil acidity regularly. Where soil testing and "
            "local recommendations support it, appropriate liming can "
            "help correct excessive acidity. Add organic matter to "
            "improve soil structure and nutrient retention."
        ),
    },
}


# ==================================================
# GET RECOMMENDATION
# ==================================================

def get_recommendation(cluster_id):
    """
    Return the recommendation profile for a cluster.
    """

    cluster_id = int(cluster_id)

    if cluster_id not in CLUSTER_PROFILES:
        raise ValueError(
            f"Unknown cluster ID: {cluster_id}"
        )

    return CLUSTER_PROFILES[cluster_id]


# ==================================================
# GET REPRESENTATIVE CROPS
# ==================================================

def get_representative_crops(cluster_id):
    """
    Return representative crops for a cluster.
    """

    recommendation = get_recommendation(cluster_id)

    return recommendation["representative_crops"]


# ==================================================
# FORMAT TEXT REPORT
#
# This will later be used as a bonus feature:
# downloadable farmer recommendation report.
# ==================================================

def create_farmer_report(cluster_id, farmer_data):
    """
    Create a plain-text recommendation report.

    Parameters
    ----------
    cluster_id : int
        Predicted K-Means cluster.

    farmer_data : dict
        Farmer input values.
    """

    recommendation = get_recommendation(cluster_id)

    report_lines = [
        "FARMER GUIDER AI - RECOMMENDATION REPORT",
        "=" * 55,
        "",
        f"Predicted Farmer Cluster: {cluster_id}",
        f"Cluster Profile: {recommendation['name']}",
        "",
        "FARMER INPUT DATA",
        "-" * 55,
    ]

    for feature, value in farmer_data.items():
        report_lines.append(
            f"{feature}: {value}"
        )

    report_lines.extend(
        [
            "",
            "CLUSTER DESCRIPTION",
            "-" * 55,
            recommendation["description"],
            "",
            "REPRESENTATIVE CROPS",
            "-" * 55,
            ", ".join(
                recommendation["representative_crops"]
            ),
            "",
            "IRRIGATION ADVICE",
            "-" * 55,
            recommendation["irrigation"],
            "",
            "FERTILIZER SUGGESTION",
            "-" * 55,
            recommendation["fertilizer"],
            "",
            "SOIL MANAGEMENT TIPS",
            "-" * 55,
            recommendation["soil_management"],
            "",
            "IMPORTANT NOTE",
            "-" * 55,
            (
                "These recommendations are educational decision-support "
                "suggestions based on cluster characteristics. Actual "
                "farm decisions should also consider crop stage, local "
                "weather, soil testing, water availability, and advice "
                "from qualified local agricultural professionals."
            ),
        ]
    )

    return "\n".join(report_lines)


# ==================================================
# TEST THIS MODULE DIRECTLY
# ==================================================

if __name__ == "__main__":

    print("\nTesting Recommendation Engine\n")

    for cluster_id in sorted(CLUSTER_PROFILES):

        recommendation = get_recommendation(
            cluster_id
        )

        print(
            f"Cluster {cluster_id}: "
            f"{recommendation['name']}"
        )

        print(
            "Representative Crops:",
            ", ".join(
                recommendation[
                    "representative_crops"
                ]
            ),
        )

        print("-" * 60)