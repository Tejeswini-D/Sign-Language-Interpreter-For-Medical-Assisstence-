---------------------------------------------------SIGN LANGUAGE INTERPRETER FOR MEDICAL ASSISSTANCE------------------------------------------------------------------
Problem Statement - In everyday hospital scenarious, dumb and deaf people find it hard to communicate their exact needs to the medical staff. In order for them to
communicate they need to have either a  translater avaialable or rely on internet sources. This creates numerous problems and prolongs communication between the
patient and staff.
Solution - A sign language interpreter that is specifically trained for words used in medical settings. Its main goal is not to form grammatically correct statements
but to communicate the patients needs clearly so necessary action can be taken.
----------------------------------------------------------------------------------------------------------------------------------------------------------------------
Files
1. asl_model_hands_pose.pkl - The trained ML model
2. collect_hands_pose.py - To collect the landmarks for various signs.
3. hand_detection.py - To detect the hands , body and face landmarks of the person.
4. live_ui.py - Working model of the application.
5. sign_data_hands_pose.csv - CSV file containing various landmark data for each word signed.
6. train_model.py - Train the ML model.
7. words.txt - A list of words the ML has been trained on.
----------------------------------------------------------------------------------------------------------------------------------------------------------------------
