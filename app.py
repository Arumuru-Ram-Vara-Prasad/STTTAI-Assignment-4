import streamlit as st
import pickle
import pandas as pd

# -----------------------------------------
# Page setup
# -----------------------------------------
st.set_page_config(page_title="UrbanNest Rent Predictor", layout="centered")
st.title("🏠 UrbanNest Rent Predictor")
st.write("Fill in the property details below and click **Predict** to get the estimated monthly rent.")

# -----------------------------------------
# Load the saved model and encoders
# -----------------------------------------
@st.cache_resource
def load_model():
    with open("models/best_rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

@st.cache_resource
def load_encoders():
    with open("models/label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return encoders

try:
    model = load_model()
    label_encoders = load_encoders()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# -----------------------------------------
# City to location mapping (from training data)
# -----------------------------------------
city_locations = {
    "Mumbai": ['Agripada', 'Airoli', 'Akurli Road', 'Akurli Road Number 1', 'Ambernath East',
               'Ambernath West', 'Andheri East', 'Andheri West', 'Babhai', 'Babhai Naka',
               'Balkum', 'Bandra East', 'Bandra Kurla Complex', 'Bandra West', 'Belapur',
               'Bhandup East', 'Bhandup West', 'Bhayandar East', 'Bhayandar West', 'Bhiwandi',
               'Boisar', 'Borivali East', 'Borivali West', 'Byculla', 'Carter Road',
               'Chembur', 'Churchgate', 'Colaba', 'Cuffe Parade', 'Cumballa Hill',
               'DN Nagar', 'Dadar East', 'Dadar West', 'Dahisar', 'Dahisar West',
               'Deonar', 'Devidas Rd', 'Dharavi', 'Diva', 'Diva Gaon',
               'Dombivali', 'Dombivali East', 'Dombivli (West)', 'Gamdevi', 'Ghansoli',
               'Ghansoli Gaon', 'Ghatkopar East', 'Ghatkopar West', 'Ghodbunder Road',
               'Girgaon', 'Goregaon East', 'Goregaon West', 'Govandi', 'Hiranandani Estates',
               'Jogeshwari East', 'Jogeshwari West', 'Juhu', 'Juhu Scheme', 'Juhu Tara Rd',
               'Kalamboli', 'Kalwa', 'Kalyan East', 'Kalyan West', 'Kandivali East',
               'Kandivali West', 'Kanjurmarg', 'Kanjurmarg East', 'Kapurbawadi', 'Kamothe',
               'Karanjade', 'Kasar vadavali', 'Kastur Park', 'Khar', 'Khar West',
               'Khardi', 'Kharghar', 'Koparkhairane Station Road', 'Koper Khairane',
               'Koproli', 'Kurla', 'Kurla East', 'Kurla West', 'Lokhandwala',
               'Lower Parel', 'MATUNGA WEST', 'Mahim', 'Mahim West', 'Majiwada thane',
               'Malabar Hill', 'Malad East', 'Malad West', 'Marine Drive', 'Marine Lines',
               'Marol andheri east', 'Matunga', 'Mira Road East', 'Mulund East', 'Mulund West',
               'Naigaon East', 'Nala Sopara', 'Nalasopara East', 'Nalasopara West',
               'Napeansea Road', 'Nerul', 'Palghar', 'Pali Hill', 'Panvel', 'Parel',
               'Parel Village', 'Peddar Road', 'Powai', 'Prabhadevi', 'Rabale',
               'Rasayani', 'Saki Naka', 'Sakinaka Andheri east', 'Sanpada', 'Santacruz East',
               'Santacruz West', 'Saphale', 'Seawoods', 'Sector 21 Ghansoli', 'Sector 5 Ghansoli',
               'Sector-15 Ghansoli', 'Sector-19 Koper Khairane', 'Sector5 Kopar Khairane',
               'Sector6 Kopar Khairane', 'Seven Bunglow', 'Sewri', 'Shil Phata', 'Sion',
               'St Andrew Rd', 'Taloja', 'Tardeo', 'Thakurli', 'Thane West', 'Titwala',
               'Ulwe', 'Vasai', 'Vasai West', 'Versova', 'Vikhroli', 'Ville Parle East',
               'Ville Parle West', 'Virar', 'Virar East', 'Virar West', 'Wadala',
               'Walkeshwar', 'Worli', 'Yari Road', 'colaba post office', 'juhu tara',
               'karanjade panvel', 'matunga east', 'nallasopara W', 'vakola santacuz e',
               'vile parle west', 'yogi nagar'],

    "Delhi": ['AGCR Enclave', 'Abul Fazal Enclave Jamia Nagar', 'Ajmeri Gate', 'Alaknanda',
              'Amrita Shergill Marg', 'Amritpuri', 'Anand Lok', 'Anand Niketan', 'Anand Vihar',
              'Ansari Nagar West', 'Ashok Nagar', 'Ashok Vihar', 'Aurungzeb Road', 'Aya Nagar',
              'B 5 Block', 'Babar Road', 'Badarpur', 'Bali Nagar', 'Baljeet Nagar', 'Bawana',
              'Bindapur', 'Block A3', 'Block AP Poorvi Pitampura', 'Block DP Poorvi Pitampura',
              'Block E Lajpat Nagar I', 'Block MP Poorvi Pitampura', 'Block PP Poorvi Pitampura',
              'Block WP Poorvi Pitampura', 'Burari', 'C R Park', 'Central Ridge Reserve Forest',
              'Chattarpur', 'Chattarpur Enclave', 'Chhatarpur Extension', 'Chhattarpur Enclave Phase1',
              'Chittaranjan Park', 'Connaught Place', 'DLF Farms', 'DLF Phase 5', 'Dabri',
              'Daheli Sujanpur', 'Dakshini Pitampura', 'Dashrath Puri', 'Defence Colony',
              'Dr Mukherji Nagar', 'Dwarka 11 Sector', 'Dwarka Mor', 'East Patel Nagar',
              'East of Kailash', 'Engineers Enclave Harsh Vihar', 'Fateh Nagar',
              'Freedom Fighters Enclave', 'Friends Colony', 'Gagan Vihar', 'Garhi',
              'Gautam Nagar', 'Geeta Colony', 'Geetanjali Enclave', 'Ghitorni', 'Govindpuri',
              'Govindpuri Extension', 'Greater Kailash', 'Greater Kailash II', 'Greater kailash 1',
              'Green Park', 'Green Park Extension', 'Gujranwala Town', 'Gulmohar Road',
              'Gulmohar park', 'Guru Angad Nagar', 'Haiderpur', 'Hauz Khas', 'Hauz Khas Enclave',
              'Hemkunt Colony', 'IP Extension', 'Inderpuri', 'Jamia Nagar', 'Janakpuri',
              'Jangpura Extension', 'Jasola', 'Jhil Mil Colony', 'Jor bagh', 'Kalkaji',
              'Kalyan Vihar', 'Kamla Nagar', 'Kapil Vihar', 'Karampura', 'Kargil Vijay Nagar',
              'Karol Bagh', 'Kaushambi', 'Khirki Extension', 'Khirki Extension Panchsheel Vihar',
              'Khushi Ram Park Delhi', 'Kirti Nagar', 'Kishan Ganj', 'Kohat Enclave',
              'Krishna Nagar', 'Ladosarai', 'Lajpat Nagar', 'Lajpat Nagar I', 'Lajpat Nagar II',
              'Lajpat Nagar III', 'Lajpat Nagar IV', 'Lajpat Nagar Vinoba Puri', 'Lodhi Estate',
              'Lodhi Gardens', 'Lodhi Road', 'Lok Vihar', 'Malcha Marg', 'Malviya Nagar',
              'Mandawali', 'Manglapuri', 'Mansa Ram Park', 'Mansarover Garden',
              'Matiala', 'Mayur Vihar', 'Mayur Vihar 1 Extension', 'Mayur Vihar II',
              'Mayur Vihar Phase II', 'Mehrauli', 'Model Town', 'Mohan Nagar', 'Moti Bagh',
              'Moti Nagar', 'Munirka', 'Nangli Sakrawati', 'Nangloi', 'Naraina', 'Naraina Vihar',
              'Navjeevan Vihar', 'Nawada', 'Nehru Place', 'New Ashok Nagar', 'New Friends Colony',
              'New Moti Nagar', 'New Rajinder Nagar', 'Nirman Vihar', 'Niti Bagh',
              'Nizamuddin East', 'Nizamuddin West', 'Old Rajender Nagar', 'PANCHSHEEL VIHAR',
              'Palam', 'Panchsheel Enclave', 'Panchsheel Park', 'Paschim Vihar', 'Patel Nagar',
              'Patparganj', 'Pitampura', 'Pitampura Vaishali', 'Poorvi Pitampura', 'Prakash Mohalla',
              'Prakash Mohalla Amritpuri', 'Prashant Vihar Sector 14', 'Preet Vihar',
              'Prithviraj Road', 'Punjabi Bagh', 'Raja garden', 'Rajinder Nagar', 'Rajouri Garden',
              'Rajpur', 'Rajpur Khurd Extension', 'Rajpur Khurd Village', 'Ramesh Nagar',
              'Razapur Khurd', 'Rohini Sector 9', 'Rohini sector 16', 'SECTOR 7 DWARKA NEW DELHI',
              'SULTANPUR', 'SURESH NAGAR', 'Safdarjung Development Area', 'Safdarjung Enclave',
              'Sagar Pur', 'Sainik Farm', 'Saket', 'Saraswati Vihar', 'Sarita Vihar',
              'Sarvodaya Enclave', 'Sarvpriya Vihar', 'Sat Bari', 'Sector 1 Dwarka',
              'Sector 10 Dwarka', 'Sector 11 Dwarka', 'Sector 11 Rohini', 'Sector 12 Dwarka',
              'Sector 13 Dwarka', 'Sector 13 Rohini', 'Sector 14 Dwarka', 'Sector 14 Rohini',
              'Sector 16 Dwarka', 'Sector 16A Dwarka', 'Sector 17 Dwarka', 'Sector 19 Dwarka',
              'Sector 2 Dwarka', 'Sector 22 Dwarka', 'Sector 22 Rohini', 'Sector 23 Dwarka',
              'Sector 23 Rohini', 'Sector 23B Dwarka', 'Sector 28 Rohini', 'Sector 3 Dwarka',
              'Sector 3 Rohini', 'Sector 34 Rohini', 'Sector 4 Dwarka', 'Sector 5 Dwarka',
              'Sector 6 Dwarka', 'Sector 6 Rohini', 'Sector 7 Dwarka', 'Sector 8 Dwarka',
              'Sector 9 Dwarka', 'Sector 9 Rohini', 'Sector-18 Dwarka', 'Sector-7 Rohini',
              'Sector-B Vasant Kunj', 'SectorB Vasant Kunj', 'Sewak Park', 'Shahdara',
              'Shahpur Jat Village', 'Shakti Nagar', 'Shakurpur Colony', 'Shalimar Bagh',
              'Shanti Niketan', 'Shastri Nagar', 'Sheikh Sarai', 'Sheikh Sarai Village',
              'Shivalik', 'Siddartha Nagar', 'Siddharth nagar', 'Sitapuri', 'Subhash Nagar',
              'Sundar Nagar', 'Sunder Nagar', 'Surajmal Vihar', 'Swasthya Vihar',
              'Tagore Garden Extension', 'Tarun Enclave', 'Tihar Village', 'Tilak Marg',
              'Tilak Nagar', 'Tri Nagar', 'Tuglak Road', 'Uday Park', 'Uttam Nagar',
              'Uttam Nagar East', 'Uttam Nagar west', 'Uttari Pitampura',
              'Vaishali Dakshini Pitampura', 'Vasant Kunj', 'Vasant Kunj Enclave',
              'Vasant Kunj Sector A', 'Vasant Vihar', 'Vijay Nagar', 'Vikas Nagar',
              'Vikas Puri', 'Vinod Nagar East', 'Vipin Garden', 'Vishnu Garden',
              'West End', 'West Patel Nagar', 'West Punjabi Bagh',
              'Westend DLF Chattarpur Farms', 'Yamuna Nagar', 'Yojna Vihar', 'Zone L Dwarka',
              'dda flat', 'dwarka sector 17', 'i p extension patparganj', 'laxmi nagar',
              'masoodpur', 'mayur vihar phase 1', 'vikaspuri'],

    "Pune": [' Kharadi', 'Aarya Chanakya Nagar', 'Agalambe', 'Akurdi', 'Alandi',
             'Ambegaon Budruk', 'Ambegaon Pathar', 'Amrut Nagar', 'Anand Nagar', 'Aundh',
             'Aundh Gaon', 'B T Kawde Road', 'BT Kawde', 'Balewadi', 'Balewadi High Street',
             'Baramati', 'Bavdhan', 'Bhairav Nagar', 'Bharati Vidyapeeth Campus', 'Bhelkenagar',
             'Bhosari', 'Bhugaon', 'Bhukum', 'Bhusari colony right', 'Bibwewadi',
             'Bibwewadi Kondhwa Road', 'Bopkhel', 'Bopodi', 'Borhade Wadi', 'Chakan',
             'Chandan Nagar', 'Charholi Budruk', 'Chikhali', 'Chinchwad', 'Chinchwade Nagar',
             'Dapodi', 'Dattavadi', 'Deccan', 'Deccan Gymkhana', 'Dhanakwadi', 'Dhanori',
             'Dharamveer Nagar', 'Dhayari', 'Dhayari Phata', 'Dhaygude Wada', 'Dighi',
             'Dighi Gaonthan', 'Erandavana', 'Erandwane', 'Fatima Nagar', 'Fursungi',
             'Gahunje', 'Ganga Dham', 'Ganj Peth', 'Gokhalenagar', 'Hadapsar', 'Hadapsar Gaon',
             'Handewadi', 'Hatti Chowk', 'Hendre Pada', 'Hingne Budrukh', 'Hinjawadi Village',
             'Hinjewadi', 'ITI road', 'Indrayani Nagar Sector 2', 'Indryani nagar',
             'Kalas', 'Kalewadi', 'Kalyani Nagar', 'Karve Nagar', 'Karve Road Erandwane',
             'Kasarwadi', 'Kasba Peth', 'Katraj', 'Keshav Nagar', 'Khadki', 'Khandve Nagar',
             'Kharadi', 'Kiwale', 'Kolwadi', 'Kondhwa', 'Kondhwa Budruk', 'Koregaon Park',
             'Kothrud', 'Kothrud Depot Road', 'Landewadi', 'Law College Road', 'Lohegaon',
             'Lulla Nagar', 'Maan', 'Magarpatta', 'Mahalunge', 'Maharashtra Housing Board',
             'Manjari', 'Manjari Budruk', 'Marunji', 'Model Colony', 'Mohammed wadi',
             'Moshi', 'Mukund Nagar', 'Mundhwa', 'NIBM', 'NIBM Annex Mohammadwadi',
             'NIBM Annexe', 'NIBM Road', 'Narayan Peth', 'Narhe', 'New DP Road',
             'New Kalyani Nagar', 'New Sangavi', 'Nigdi', 'Nigdi Sector 26', 'Old Sangvi',
             'Padmavati', 'Palava', 'Parihar Chowk', 'Pashan', 'Pashan Sus Road',
             'Patil Nager', 'Pimple Gurav', 'Pimple Nilakh', 'Pimple Saudagar', 'Pimpri',
             'Pimpri Chinchwad', 'Piramal Nagar Housing Society Road', 'Pisoli', 'Porwal Road',
             'Prabhat Road', 'Pradhikaran Nigdi', 'Pratik Nagar Mohanwadi', 'Punawale',
             'Purnanagar', 'RMC Garden, Wagholi', 'Rahatani', 'Rambaug Colony', 'Ravet',
             'Renuka Nagar', 'Sadashiv Peth', 'Sahakar Nagar', 'Sakal Nagar', 'Salunke Vihar',
             'Sanaswadi', 'Sanewadi', 'Sangamvadi', 'Sant tukaram Nagar', 'Santnagar',
             'Santosh Nagar', 'Saswad', 'Satara road', 'Sector 11', 'Sector 12 Kharghar',
             'Sector 21 Kamothe', 'Sector 25 Pradhikaran', 'Senapati Bapat Road',
             'Shewalewadi', 'Shikrapur', 'Shikshak nagar', 'Shindenagar', 'Shirur',
             'Shivaji Nagar', 'Shivane', 'Shivtirth Nagar', 'Somatane Phata', 'Someshwarwadi',
             'Somnath Nagar', 'Sopan Baug', 'Sukhsagar Nagar', 'Sunarwadi', 'Suyog Nagar',
             'Sus', 'Swargate', 'Syndicate', 'Talegaon', 'Talegaon Dabhade',
             'Taljai Temple Road', 'Talwade', 'Tathawade', 'Teen Hatti Chowk Road',
             'Thergaon', 'Tingre Nagar', 'Tukaram Nagar', 'Tulaja Bhawani Nagar',
             'Ubale Nagar', 'Undri', 'Vadgaon Budruk', 'Vanaz corner', 'Veerbhadra Nagar',
             'Vevoor', 'Viman Nagar', 'Vishnupuram Colony', 'Vishrantwadi', 'Wadgaon Budruk',
             'Wadgaon Sheri', 'Wagholi', 'Wakad', 'Walhekarwadi Chinchwad', 'Wanowrie',
             'Wanwadi', 'Warje', 'Warje Malwadi', 'Yerawada', 'Yewalewadi', 'charholi Khurd',
             'hingne Khurd', 'kesnand', 'khese park'],

    "Hisar": ['DN Nagar', 'Lokhandwala', 'Versova']
}

# -----------------------------------------
# Input Form
# -----------------------------------------
st.subheader("Property Details")

col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", options=["Mumbai", "Delhi", "Pune", "Hisar"])

with col2:
    location_options = city_locations.get(city, [])
    location = st.selectbox("Location", options=location_options)

col3, col4 = st.columns(2)

with col3:
    property_type = st.selectbox(
        "Property Type",
        options=["Apartment", "Independent Floor", "Independent House", "Studio Apartment", "Villa", "penthouse"]
    )

with col4:
    status = st.selectbox(
        "Furnishing Status",
        options=["Furnished", "Semi-Furnished", "Unfurnished"]
    )

col5, col6 = st.columns(2)

with col5:
    bhk = st.selectbox("Property Category", options=[1, 0], format_func=lambda x: "BHK (Bedroom Hall Kitchen)" if x == 1 else "RK (Room Kitchen)")

with col6:
    rooms_num = st.number_input("Number of Rooms", min_value=1, max_value=12, value=2, step=1)

col7, col8 = st.columns(2)

with col7:
    num_bathrooms = st.number_input("Number of Bathrooms", min_value=0, max_value=10, value=1, step=1)

with col8:
    num_balconies = st.number_input("Number of Balconies", min_value=0, max_value=8, value=1, step=1)

col9, col10 = st.columns(2)

with col9:
    size = st.number_input("Size (sq ft)", min_value=150, max_value=15000, value=800, step=50)

with col10:
    security_deposit = st.number_input("Security Deposit (₹)", min_value=0, max_value=11500000, value=50000, step=5000)

col11, col12 = st.columns(2)

with col11:
    is_negotiable = st.selectbox("Is Rent Negotiable?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col12:
    verification_days = st.number_input("Days Since Posted", min_value=0, max_value=1825, value=30, step=1)

col13, col14 = st.columns(2)

with col13:
    latitude = st.number_input("Latitude", value=19.076, format="%.6f")

with col14:
    longitude = st.number_input("Longitude", value=72.877, format="%.6f")

# -----------------------------------------
# Predict Button
# -----------------------------------------
st.write("")  # just some spacing

if st.button("🔍 Predict Rent"):

    try:
        # Step 1: encode the categorical features using saved label encoders
        city_encoded = label_encoders["city"].transform([city])[0]
        location_encoded = label_encoders["location"].transform([location])[0]
        status_encoded = label_encoders["Status"].transform([status])[0]
        property_type_encoded = label_encoders["property_type"].transform([property_type])[0]

        # Step 2: build the feature dataframe in the exact same column order as training
        input_data = pd.DataFrame([{
            "location": location_encoded,
            "city": city_encoded,
            "latitude": latitude,
            "longitude": longitude,
            "numBathrooms": num_bathrooms,
            "numBalconies": num_balconies,
            "isNegotiable": is_negotiable,
            "SecurityDeposit": security_deposit,
            "Status": status_encoded,
            "Size_ft²": size,
            "BHK": bhk,
            "rooms_num": rooms_num,
            "property_type": property_type_encoded,
            "verification_days": verification_days
        }])

        # Step 3: make prediction
        prediction = model.predict(input_data)[0]

        # Step 4: show result
        st.success(f"💰 Estimated Monthly Rent: ₹{prediction:,.0f}")

    except ValueError as e:
        st.error(f"Encoding error - a value wasn't seen during training: {e}")
    except Exception as e:
        st.error(f"Something went wrong: {e}")