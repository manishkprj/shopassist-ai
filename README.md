# ShopAssist AI - Intelligent Laptop Recommendation Chatbot

An AI-powered conversational chatbot that helps users find the perfect laptop based on their requirements through natural language interaction. Built with OpenAI GPT-4o and Flask.

## Overview

ShopAssist AI uses conversational AI to understand user preferences and recommend laptops from a dataset of 1000 laptops. The system intelligently extracts user requirements through natural dialogue and matches them with laptop specifications using a smart scoring algorithm.

## Features

- **Conversational Preference Extraction**: Natural language understanding to gather user requirements
- **6 Key Preference Categories**:
  - GPU Intensity (graphics performance)
  - Display Quality (screen resolution/type)
  - Portability (weight-based mobility)
  - Multitasking Capability (RAM requirements)
  - Processing Speed (CPU performance)
  - Budget (price constraints)
- **AI-Powered Feature Classification**: Automatically categorizes laptop specs into structured features
- **Intelligent Recommendation Engine**: Scores and ranks 1000+ laptops based on user needs
- **Content Moderation**: Built-in safety filters for appropriate conversations
- **Follow-up Query Handling**: Answer detailed questions about recommended laptops
- **Real-time Chat Interface**: Clean, responsive web UI with Bootstrap

## Tech Stack

- **Backend**: Python 3.x, Flask
- **AI/NLP**: OpenAI GPT-4o with Function Calling
- **Data Processing**: Pandas
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **API Integration**: OpenAI Python SDK
- **Retry Logic**: Tenacity (exponential backoff)

## Dataset

- **Size**: 1000 laptops
- **Features**: 18 columns including Brand, Model, CPU, RAM, GPU, Display, Storage, Price, etc.
- **Price Range**: 25,000 - 100,000 INR
- **Enhanced Data**: Pre-extracted AI features for faster recommendations

## Installation

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/shopassist-ai.git
   cd shopassist-ai
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install flask openai pandas tenacity
   ```

4. **Set up OpenAI API Key**

   Create a file named `OpenAI_API_Key.txt` in the root directory and paste your API key:
   ```
   sk-your-api-key-here
   ```

   Alternatively, set it as an environment variable:
   ```bash
   export OPENAI_API_KEY='sk-your-api-key-here'
   ```

5. **Ensure dataset files are present**
   - `laptop_dataset.csv` - Original dataset
   - `updated_laptop_2.csv` - Enhanced dataset with extracted features

## Usage

### Running the Application

1. **Start the Flask server**
   ```bash
   python ui.py
   ```

2. **Open your browser**
   Navigate to: `http://localhost:5000`

3. **Start chatting**
   - Describe your laptop needs in natural language
   - Answer the chatbot's clarifying questions
   - Receive top 3 personalized recommendations
   - Ask follow-up questions about recommended laptops

### Example Conversation

```
User: I need a laptop for video editing
Bot: Great! What resolution videos do you typically work with? 1080p, 4K, or higher?

User: 4K videos, and I travel a lot so portability is important
Bot: What's your budget for this laptop?

User: Around 1 lakh rupees
Bot: [Provides top 3 recommendations with detailed specifications]

User: Tell me more about the first laptop's battery life
Bot: [Provides detailed information about the recommended laptop]
```

### Resetting Conversation

- Click "End Conversation" button in the UI
- Or type "exit" in the chat

## Project Structure

```
shopassist-ai/
├── backend.py                 # Core AI logic and recommendation engine
├── ui.py                      # Flask web server
├── laptop_dataset.csv         # Original laptop dataset
├── updated_laptop_2.csv       # Enhanced dataset with AI features
├── OpenAI_API_Key.txt        # API key (not committed to git)
├── templates/
│   └── index.html            # Chat interface
├── static/
│   └── send.png              # Send button icon
└── README.md                 # This file
```

## How It Works

### Architecture Flow

```
User Input → Moderation Check → Intent Confirmation → Feature Extraction
                                                          ↓
                                        Laptop Matching & Scoring
                                                          ↓
                                        Recommendation Generation
                                                          ↓
                                        Follow-up Query Handling
```

### Scoring Algorithm

1. **Budget Filtering**: Filters laptops within user's budget
2. **Feature Matching**: Compares user preferences with laptop features
3. **Scoring System**: Each matching feature adds 1 point (max 5 points)
4. **Quality Filter**: Only returns laptops with score > 2
5. **Top 3 Selection**: Ranks and returns best 3 matches

### AI Feature Classification

The system uses GPT-4o to classify laptop specifications:

- **GPU**: Low (integrated), Medium (mid-range), High (RTX-level)
- **Display**: Low (<FHD), Medium (FHD), High (4K/HDR)
- **Portability**: High (<1.5kg), Medium (1.5-2.5kg), Low (>2.5kg)
- **Multitasking**: Low (8GB), Medium (16GB), High (32GB+)
- **Processing**: Low (i3/R3), Medium (i5/R5), High (i7/R7+)

## API Usage

### Main Backend Functions

```python
# Initialize conversation
initialize_conversation()

# Process user input
dialogue_mgmt_system(user_input, conversation_history)

# Extract preferences from conversation
extract_preferences(conversation_history)

# Get laptop recommendations
compare_laptops_with_user(user_preferences, laptop_df)
```

## Configuration

### OpenAI Model Settings

Default configuration in `backend.py`:
- Model: `gpt-4o`
- Temperature: 0.7
- Max Tokens: 500

Modify these parameters in the respective functions for different behavior.

## Security & Privacy

- **Content Moderation**: All user inputs are checked using OpenAI Moderation API
- **API Key Security**: Store API key in `OpenAI_API_Key.txt` (not committed to version control)
- **No User Data Storage**: Conversations are maintained in memory only

## Limitations

- **Single User**: Current implementation supports one user at a time (stateful)
- **In-Memory State**: Conversation history not persisted across server restarts
- **Dataset Size**: Limited to 1000 laptops (can be expanded)
- **Language**: English only
- **Currency**: Prices in INR only

## Troubleshooting

### Common Issues

**Issue**: `openai.OpenAIError: Invalid API key`
- **Solution**: Check that `OpenAI_API_Key.txt` exists and contains a valid API key

**Issue**: `FileNotFoundError: laptop_dataset.csv not found`
- **Solution**: Ensure both CSV files are in the root directory

**Issue**: Port 5000 already in use
- **Solution**: Change port in `ui.py` or kill process using port 5000

**Issue**: No recommendations returned
- **Solution**: Try adjusting budget or requirements; ensure dataset is loaded correctly

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI for GPT-4o API
- Flask framework for web server
- Bootstrap for UI components
- Laptop dataset sources

## Contact

For questions or support, please open an issue in the GitHub repository.

---

**Created by [@manishkprj](https://github.com/manishkprj) - feel free to contact me!**