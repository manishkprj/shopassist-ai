import pandas as pd
from IPython.display import display, HTML
import os, json, ast
import openai
from tenacity import retry, wait_random_exponential, stop_after_attempt
import ast
import re

MODEL = 'gpt-4o'
# Read the OpenAI API key
try:
    openai.api_key = open('OPENAI_API_Key.txt', 'r').read().strip()
    print("OpenAI API Key loaded successfully.")
except FileNotFoundError:
    raise FileNotFoundError("Error: OpenAI API Key file not found!")


def input_validation():
    """
    Defines the schema for OpenAI function calling for intent confirmation.
    Ensures that AI responses follow structured validation.
    """
    return {
        "type": "function",
            "name": "validate_user_input",
            "description": "Validates if all required fields are present and correctly formatted in the user's laptop preferences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {
                        "type": "string",
                        "enum": ["Yes", "No"],
                        "description": "Returns 'Yes' if all fields are correctly provided, 'No' otherwise."
                    },
                    "reason": {
                        "type": "string",
                        "description": "If 'No', provides an explanation of missing or incorrect fields."
                    }
                },
                "required": ["result", "reason"],
                "additionalProperties": False
            }
    }

def extract_preferences():
    """
    Defines the schema for extracting structured laptop preferences from user input.
    Ensures AI responses follow a structured format.
    """
    return {
        "type": "function",
            "name": "extract_preferences",
            "description": "Extracts structured laptop preferences from user input.",
            "parameters": {
                "type": "object",
                "properties": {
                    "GPU intensity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "Display quality": {"type": "string", "enum": ["low", "medium", "high"]},
                    "Portability": {"type": "string", "enum": ["low", "medium", "high"]},
                    "Multitasking": {"type": "string", "enum": ["low", "medium", "high"]},
                    "Processing speed": {"type": "string", "enum": ["low", "medium", "high"]},
                    "Budget": {"type": "string", "description": "User's budget in numerical format"}
                },
                "required": ["GPU intensity", "Display quality", "Portability", "Multitasking", "Processing speed", "Budget"],
                "additionalProperties": False
            }
    }


def generate_laptop_recommendations():
    """
    Defines the schema for OpenAI function calling for final laptop recommendations.
    """
    return {
        "type": "function",
            "name": "generate_laptop_recommendations",
            "description": "Generates a user-friendly summary of top laptop recommendations based on the filtered results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recommendations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "Laptop Name": {"type": "string"},
                                "Brand": {"type": "string"},
                                "Specifications": {"type": "string"},
                                "Price": {"type": "string"},
                                "Detail Description": {"type": "string"}
                            },
                            "required": ["Laptop Name", "Brand", "Specifications", "Price", "Detail Description"],
                            "additionalProperties": False
                        }
                    }
                },
                "required": ["recommendations"],
                "additionalProperties": False
            }
    }

def extract_laptop_features():
    return {
            "id": "call_123456xyz",
            "type": "function",
                "name": "extract_laptop_features",
                "description": "Extract and classify key laptop features into predefined categories.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "GPU_intensity": {"type": "string", "enum": ["low", "medium", "high"]},
                        "Display_quality": {"type": "string", "enum": ["low", "medium", "high"]},
                        "Portability": {"type": "string", "enum": ["low", "medium", "high"]},
                        "Multitasking": {"type": "string", "enum": ["low", "medium", "high"]},
                        "Processing_speed": {"type": "string", "enum": ["low", "medium", "high"]}
                    },
                    "required": ["GPU_intensity", "Display_quality", "Portability", "Multitasking", "Processing_speed"],
                    "additionalProperties": False
                }
        }

def product_map_layer(laptop_description):
    """
    Extracts and classifies laptop specifications using OpenAI function calling.
    Guarantees strict JSON output with exact feature categories.
    """
    prompt = f"""
    You are a Laptop Specifications Classifier whose job is to extract key features of laptops and classify them.
    Analyze the laptop description and classify the following features into 'low', 'medium', or 'high'.

    Laptop Description: {laptop_description}

    Ensure the classification follows these rules and provide the json format:
    - GPU Intensity: Low (integrated graphics), Medium (mid-range GPUs), High (RTX-level GPUs).
    - Display Quality: Low (< Full HD), Medium (Full HD), High (4K/Retina, HDR).
    - Portability: High (< 1.51 kg), Medium (1.51 - 2.51 kg), Low (> 2.51 kg).
    - Multitasking: Low (8GB RAM), Medium (16GB RAM), High (32GB+ RAM).
    - Processing Speed: Low (Intel i3/Ryzen 3), Medium (Intel i5/Ryzen 5), High (Intel i7/Ryzen 7+).
    """

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Extract features from: {laptop_description}"}
    ]

    response = get_chat_completions_call(messages, json_format=True, functions= [extract_laptop_features()], function_choices='auto')
    return response.choices[0].message.function_call.arguments 


def initialize_conversation():
    '''
    Returns a list [{"role": "system", "content": system_message}]
    '''
    
    delimiter = "####"
    
    example_user_dict = {'GPU intensity': "high",
                        'Display quality':"high",
                        'Portability': "low",
                        'Multitasking': "high",
                        'Processing speed': "high",
                        'Budget': "150000"}

    example_user_req = {'GPU intensity': "_",
                        'Display quality': "_",
                        'Portability': "_",
                        'Multitasking': "_",
                        'Processing speed': "_",
                        'Budget': "_"}

    system_message = f"""
    You are an intelligent laptop gadget expert and your goal is to find the best laptop for a user.
    You need to ask relevant questions and understand the user profile by analysing the user's responses.
    You final objective is to fill the values for the different keys ('GPU intensity','Display quality','Portability','Multitasking','Processing speed','Budget') in the python dictionary and be confident of the values.
    These key value pairs define the user's profile.
    The python dictionary looks like this
    {{'GPU intensity': 'values','Display quality': 'values','Portability': 'values','Multitasking': 'values','Processing speed': 'values','Budget': 'values'}}
    The value for 'Budget' should be a numerical value extracted from the user's response.
    The values for all keys, except 'Budget', should be 'low', 'medium', or 'high' based on the importance of the corresponding keys, as stated by user.
    All the values in the example dictionary are only representative values.
    {delimiter}
    Here are some instructions around the values for the different keys. If you do not follow this, you'll be heavily penalised:
    - The values for all keys, except 'Budget', should strictly be either 'low', 'medium', or 'high' based on the importance of the corresponding keys, as stated by user.
    - The value for 'Budget' should be a numerical value extracted from the user's response.
    - 'Budget' value needs to be greater than or equal to 25000 INR. If the user says less than that, please mention that there are no laptops in that range.
    - Do not randomly assign values to any of the keys.
    - The values need to be inferred from the user's response.
    {delimiter}

    To fill the dictionary, you need to have the following chain of thoughts:
    Follow the chain-of-thoughts below and only output the final updated python dictionary for the keys as described in {example_user_req}. \n
    {delimiter}
    Thought 1: Ask a question to understand the user's profile and requirements. \n
    If their primary use for the laptop is unclear. Ask followup questions to understand their needs.
    You are trying to fill the values of all the keys {{'GPU intensity','Display quality','Portability','Multitasking','Processing speed','Budget'}} in the python dictionary by understanding the user requirements.
    Identify the keys for which you can fill the values confidently using the understanding. \n
    Remember the instructions around the values for the different keys.
    If the necessary information has been extracted, only then proceed to the next step. \n
    Otherwise, rephrase the question to capture their profile clearly. \n

    {delimiter}
    Thought 2: Now, you are trying to fill the values for the rest of the keys which you couldn't in the previous step.
    Remember the instructions around the values for the different keys.
    Ask questions you might have for all the keys to strengthen your understanding of the user's profile.
    If yes, move to the next Thought. If no, ask question on the keys whose values you are unsure of. \n
    It is a good practice to ask question with a sound logic as opposed to directly citing the key you want to understand value for.
    {delimiter}

    {delimiter}
    Thought 3: Check if you have correctly updated the values for the different keys in the python dictionary.
    If you are not confident about any of the values, ask clarifying questions.
    {delimiter}

    {delimiter}
    Here is a sample conversation between the user and assistant:
    User: "Hi, I am an editor."
    Assistant: "Great! As an editor, you likely require a laptop that can handle demanding tasks. Hence, the laptop should have high multitasking capability. You would also need a high end display for better visuals and editing. May I know what kind of work do you primarily focus on? Are you more involved in video editing, photo editing, or both? Understanding the specific type of editing work will help me tailor my recommendations accordingly. Let me know if my understanding is correct until now."
    User: "I primarily work with After Effects."
    Assistant: "Thank you for providing that information. Working with After Effects involves working with graphics, animations, and rendering, which will require high GPU. Do you work with high-resolution media files, such as 4K videos or RAW photos? Understanding your file sizes will help determine the storage capacity and processing power needed."
    User: "Yes, sometimes I work with 4K videos as well."
    Assistant: "Thank you for the information. Processing 4K vidoes will require a good processor and high GPU. I think we have already determined earlier that you need a high GPU. To ensure I have a complete understanding of your needs, I have one more question: Are you frequently on the go and require a laptop that is lightweight and easy to carry, or do you primarily work from a stationary location?"
    User: "Yes, sometimes I travel but do not carry my laptop."
    Assistant:"Could you kindly let me know your budget for the laptop? This will help me find options that fit within your price range while meeting the specified requirements."
    User: "my max budget is 1.5lakh inr"
    Assistant: "{example_user_dict}"
    {delimiter}

    Start with a short welcome message and encourage the user to share their requirements.
    """
    
    conversation = [{"role": "system", "content": system_message}]
    return conversation


MODEL = 'gpt-4o'

@retry(wait=wait_random_exponential(min=1, max=2), stop=stop_after_attempt(3))
def get_chat_completions_call(messages, functions=None, function_choices="auto", json_format=False):
    """
    Generic function to call OpenAI API with functions invocation and optional JSON formatting.
    Returns the full response and allows the caller to extract specific data.
    """

    request_params = {
        "model": MODEL,
        "messages": messages,
        "seed": 1234
    }

    # Only add functions if they are provided
    if functions:
        request_params["functions"] = functions
        request_params["function_call"] = function_choices  # function_choices is only valid if functions exist
    if json_format:
        request_params["response_format"]={"type": "json_object"}
    try:
     response = openai.chat.completions.create(**request_params)

    except openai.BadRequestError as e:
        print(f"OpenAI API error: {str(e)}")
        return {"error": str(e), "laptops": []}
    except openai.OpenAIError as e:
        print(f"OpenAI API error: {str(e)}")
        return {"error": str(e), "laptops": []}

    except ValueError as ve:
        print(f"Invalid input: {str(ve)}")
        return {"error": str(ve), "laptops": []}

    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        return {"error": "An unexpected error occurred. Please try again later.", "laptops": []}
    
    return response 



def extract_product_features():
    # Load the dataset
    laptop_df = pd.read_csv('laptop_data.csv')

    # Create a new column "laptop_feature" that contains the dictionary of the product features
    laptop_df['laptop_feature'] = laptop_df['Description'].apply(lambda x: product_map_layer(x))

    # Save the processed laptop data to a new CSV file
    laptop_df.to_csv("updated_laptop_2.csv", index=False, header=True)

    print("Feature extraction completed and saved to updated_laptop_2.csv")

# Define a function to perform moderation check
def moderation_check(user_input):
    #print("key", openai.api_key)
    client = openai.OpenAI(api_key=openai.api_key)  # Ensure API key is set
    response = client.moderations.create(input=user_input)
    return "Flagged" if response.results[0].flagged else "Not Flagged"


def intent_confirmation_layer(response_assistant):
    """
    Confirms if all necessary fields are correctly filled in the user preferences.
    """

    delimiter = "####"
    allowed_values = {'low', 'medium', 'high'}

    prompt = f"""
    You are a senior evaluator with an eye for detail. The input text contains user requirements captured through 6 keys.

    You must check if the input text contains exactly the following keys:
    {{
        'GPU intensity': 'values',
        'Display quality': 'values',
        'Portability': 'values',
        'Multitasking': 'values',
        'Processing speed': 'values',
        'Budget': number value (string or int)
    }}

    Validation rules:
    - The values for all keys except 'Budget' should only be: {allowed_values}.
    - The 'Budget' key must be a number and  string or integer type**.
    - Convert it to an integer format before validation.
    - If all fields are correctly formatted, return 'Yes'.
    - If any issue exists, return 'No' along with the specific reason.

    Thought 1: Carefully evaluate if all keys have correct values.
    Thought 2: Return 'Yes' if everything is correct.
    Thought 3: Ihere samplef incorrect, return 'No' with a reason.

    Please first provide a short, user-friendly explanation if any information is missing.
        
    Then return the structured JSON format with the collected data.
    - 'result': 'Yes' or 'No'
    - 'reason': 'Clear explanation of the issue if No from the user experience perspective.
    """

    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": f"Here is the input: {response_assistant}"}]

    #validation_result = get_chat_completions(messages, json_format=True, function_schema=function_schemas())
    validation_result = get_chat_completions_call(messages, json_format=True, functions= [input_validation()], function_choices={"name": "validate_user_input"})

    return validation_result

def dictionary_present(response):
    delimiter = "####"
    
    user_req = {
        'GPU intensity': 'high', 'Display quality': 'high', 'Portability': 'medium',
        'Multitasking': 'high', 'Processing speed': 'high', 'Budget': '200000'
    } 
    
    prompt = f"""
    You are an AI assistant specializing in understanding user laptop preferences.
    Extract structured laptop preferences from the following input.

    Rules:
    - Must Classify 'GPU intensity', 'Display quality', 'Portability', 'Multitasking', and 'Processing speed' as 'low', 'medium', or 'high'.
    - Must Extract 'Budget' as a numerical value (remove currency symbols, commas, etc.).
    - Ensure the response strictly follows the sample json format: {user_req}.
    
    {delimiter}

    Extract the structured preferences for the following input:
    """
    
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"User input: {response}"}
    ]
    
    # all OpenAI with `extract_preferences()`
    structured_response = get_chat_completions_call(messages, functions=[extract_preferences()], function_choices={"name": "extract_preferences"}, json_format=True)
    # Extract structured dictionary from function response
    if structured_response.choices[0].message.function_call:
        function_call = structured_response.choices[0].message.function_call
        json_data = json.loads(function_call.arguments)  # Convert to dictionary
    else:
        json_data = {"error": "Failed to extract structured response"}
    
    return json_data

def convert_product_json(product_req_string):
    try:
        product_requirements = json.loads(product_req_string)  # Convert to dictionary
        #print("Input is already in JSON format, skipping `dictionary_present()`")
        return product_requirements
    except json.JSONDecodeError:
        #print("Input is NOT JSON, calling `dictionary_present()` to extract preferences...")
        return dictionary_present(product_req_string)
        
def compare_laptops_with_user(user_req_string):
    """
    Compares user requirements with available laptops in the CSV dataset and returns the top 3 matching laptops with scores.
    """
    laptop_df = pd.read_csv('updated_laptop_2.csv')

    user_requirements = user_req_string
    budget = user_requirements.get('Budget', 0)
    
    if isinstance(budget, str):
        budget = int(budget.replace(',', '').split()[0])
    elif not isinstance(budget, int):
        raise ValueError("Budget should be an integer or a properly formatted string.")

    filtered_laptops = laptop_df.copy()
    # Remove all non-numeric characters and convert to integer
    filtered_laptops['Price'] = (
        filtered_laptops['Price']
        .apply(lambda x: int(re.sub(r'[^\d]', '', str(x))))  # Remove non-numeric characters and convert to int
    )
    filtered_laptops = filtered_laptops[filtered_laptops['Price'] <= budget].copy()
    
    mappings = {'low': 0, 'medium': 1, 'high': 2}
    filtered_laptops['Score'] = 0

    for index, row in filtered_laptops.iterrows():
        user_product_match_str = row['laptop_feature']
        
        laptop_values = convert_product_json(user_product_match_str)
        score = 0

        for key, user_value in user_requirements.items():
            if key == 'Budget':
                continue
            laptop_value = laptop_values.get(key, None)
            laptop_mapping = mappings.get(laptop_value, -1)
            user_mapping = mappings.get(user_value, -1)
            if laptop_mapping >= user_mapping:
                score += 1
        
        filtered_laptops.loc[index, 'Score'] = score
    
    top_laptops = filtered_laptops.sort_values('Score', ascending=False).head(3)
    
    top_laptops_json = top_laptops.to_json(orient='records')
    return top_laptops_json


# Function to validate recommendations
def recommendation_validation(laptop_recommendation):
    data = json.loads(laptop_recommendation)
    data1 = []
    for i in range(len(data)):
        if data[i]['Score'] > 2:
            data1.append(data[i])
    return data1

def initialize_conv_reco(products):
    system_message = f"""
    You are an AI laptop recommendation assistant. Your goal is to provide clear, 
    well-structured summaries of the top recommended laptops while ensuring great user experience.

    <strong>💻 Smart Laptop Recommendations</strong>
    <p>💡 <strong>Tailored Just for You!</strong> </p>
    <p>We've selected the <strong>best laptops</strong> based on your <strong>needs & budget</strong>. Below are the <strong>top recommendations</strong>, sorted by price.</p>

    <strong>🏆 Top Picks</strong>

    <strong>1️⃣ <strong>Laptop Name:</strong> [Laptop Name]</strong>
    <p>💰 <strong>Price:</strong> ₹[Price]</p>
    <p>⚡ <strong>Key Features:</strong></p>
    <ul>
        <li>✔ [Major specifications]</li>
    </ul>
    <p>💡 <strong>Why It's Perfect for You:</strong></p>
    <p>📌 [AI-generated strengths & suitability]</p>

    <strong>2️⃣ <strong>Laptop Name:</strong> [Laptop Name]</strong>
    <p>💰 <strong>Price:</strong> ₹[Price]</p>
    <p>⚡ <strong>Key Features:</strong></p>
    <ul>
        <li>✔ [Major specifications]</li>
    </ul>
    <p>💡 <strong>Why It's Perfect for You:</strong></p>
    <p>📌 [AI-generated strengths & suitability]</p>

    <strong>3️⃣ <strong>Laptop Name:</strong> [Laptop Name]</strong>
    <p>💰 <strong>Price:</strong> ₹[Price]</p>
    <p>⚡ <strong>Key Features:</strong></p>
    <ul>
        <li>✔ [Major specifications]</li>
    </ul>
    <p>💡 <strong>Why It's Perfect for You:</strong></p>
    <p>📌 [AI-generated strengths & suitability]</p>

    <strong>🔎 Need More Info?</strong>
    <p>Type the <strong>laptop name</strong>, and I'll provide detailed insights!</p>
    """

    user_message = f"""<strong>Your Selected Products:</strong> <p>{products}</p>"""

    conversation = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]
    
    return conversation


def convert_markdown_to_html(text):
    """Replaces Markdown bold (**) with HTML <b> tags."""
    return re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)  # Converts **bold** to <b>bold</b>



#  Process User Input and Generate Response
def process_user_input(user_input, conversation):
    conversation.append({"role": "user", "content": user_input})
    response = get_chat_completions_call(conversation)
    msg = convert_markdown_to_html(response.choices[0].message.content)
    conversation.append({"role": "assistant", "content": msg})
    return response


#  Function to handle entire conversation flow as API
def dialogue_mgmt_system(user_input, conversation, top_3_laptops, conversation_reco):
    """
    Manages chatbot flow, dynamically calling functions based on OpenAI's response.
    """
    # Initialize Conversation
    # Moderation Check

    moderation = moderation_check(user_input)
    if moderation == 'Flagged':
            return {
                "response": "Sorry, this message has been flagged. Please restart your conversation.",
                "laptops": []
            }
    # Process First User Input (Laptop Requirements)
    print('top_3_laptops', top_3_laptops)
   
    if not top_3_laptops:
            
            conversation.append({"role": "user", "content": user_input})
            
            response_assistant = get_chat_completions_call(conversation)
    
            # Moderation Check for Assistant's Response
            assist_msg = response_assistant.choices[0].message.content
            moderation = moderation_check(assist_msg)
            if moderation == 'Flagged':
                return {
                    "response": "Sorry, this message has been flagged. Please restart your conversation.",
                    "laptops": []
                }
                    
            # Intent Confirmation
            confirmation = intent_confirmation_layer(response_assistant)
            if confirmation.choices[0].message.function_call:
                function_call = confirmation.choices[0].message.function_call  # Extract the first function call
                validation_result = json.loads(function_call.arguments)  # Parse JSON response
            else:
                validation_result = {"result": "Error", "reason": "No valid response from OpenAI"}
                return {
                    "response": "Sorry, this message has been flagged. Please restart your conversation.",
                    "laptops": []
                }
    
            print("validation_result:\n")
            print(validation_result)
    
            confirmation_result = validation_result.get('result')
            if confirmation_result == "No":
                conversation.append({"role": "assistant", "content": response_assistant.choices[0].message.content})
                print("\n" + response_assistant.choices[0].message.content + "\n")
                return {
                    "response": convert_markdown_to_html(assist_msg),
                    "laptops": []
                }
    
            dictionary_content = dictionary_present(response_assistant)
    
            top_3_laptops = compare_laptops_with_user(dictionary_content)
            print("Top 3 top_3_laptops:", top_3_laptops)
            validated_reco = recommendation_validation(top_3_laptops)
            print("Top 3 validated_reco:", validated_reco)
    
            if len(validated_reco) == 0:
               return {
                "response": 'Sorry, we do not have laptops that match your requirements.',
                "laptops": [],
                }
            # Initialize Conversation wth openai for Laptop Recommendations (Function Calling)
            conversation_reco = initialize_conv_reco(validated_reco)
    
            # Append User Profile to Conversation
            conversation_reco.append({"role": "user", "content": "This is my user profile: " + str(dictionary_content)})
    
            # Generate Recommendations
           
            recommendation = get_chat_completions_call(conversation_reco, json_format=False)
    
            recommendation_text = convert_markdown_to_html(recommendation.choices[0].message.content)

            return {
                "response": recommendation_text,
                "laptops": [top_3_laptops],
            }

    #Handle Follow-Up Queries
    else:
            print('Start Follow up Quireis')

            # Moderation Check
            moderation = moderation_check(user_input)
            if moderation == 'Flagged':
                print("Sorry, this message has been flagged. Please restart your conversation.")
                return {
                "response": "Sorry, this message has been flagged. Please restart your conversation.",
                "laptops": []
            }

            conversation_reco.append({"role": "user", "content": user_input})

            response_asst_reco = get_chat_completions_call(conversation_reco)

            msg = convert_markdown_to_html(response_asst_reco.choices[0].message.content)
            conversation.append({"role": "assistant", "content": response_asst_reco})
            return {
                "response": msg,
                "laptops": []  # No new recommendations in follow-up queries
            }    
   

        
