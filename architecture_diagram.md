# Disease Prediction System Architecture

## System Architecture Overview

```
┌───────────────────────────────────────────────────────────────────────────┐
│                                                                           │
│                        DISEASE PREDICTION SYSTEM                          │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘
                                    │
                ┌──────────────────┼──────────────────┐
                │                  │                  │
                ▼                  ▼                  ▼
┌───────────────────────┐ ┌───────────────────┐ ┌───────────────────────┐
│    User Interface     │ │    Application    │ │   Admin Interface     │
│  ┌─────────────────┐  │ │     Server       │ │ ┌─────────────────┐   │
│  │ Web Browser     │◄─┼─┼─────────┐        │ │ │ User Management │   │
│  └─────────────────┘  │ │         │        │ │ └─────────────────┘   │
│  ┌─────────────────┐  │ │         │        │ │ ┌─────────────────┐   │
│  │ Symptom Input   │◄─┼─┤  Flask  │◄───────┼─┼─┤ System Settings │   │
│  └─────────────────┘  │ │   Web   │        │ │ └─────────────────┘   │
│  ┌─────────────────┐  │ │   App   │        │ │ ┌─────────────────┐   │
│  │ Results Display │◄─┼─┤         │◄───────┼─┼─┤ Model Training  │   │
│  └─────────────────┘  │ │         │        │ │ └─────────────────┘   │
└───────────────────────┘ └─────────┼────────┘ └───────────────────────┘
                                    │
                ┌──────────────────┼──────────────────┐
                │                  │                  │
                ▼                  ▼                  ▼
┌───────────────────────┐ ┌───────────────────┐ ┌───────────────────────┐
│  Machine Learning     │ │  Data Storage     │ │ Report Generation     │
│  ┌─────────────────┐  │ │ ┌─────────────┐   │ │ ┌─────────────────┐   │
│  │ Naive Bayes     │  │ │ │ SQLite DB   │   │ │ │ PDF Generation │   │
│  └─────────────────┘  │ │ └─────────────┘   │ │ └─────────────────┘   │
│  ┌─────────────────┐  │ │ ┌─────────────┐   │ │ ┌─────────────────┐   │
│  │ Model Training  │  │ │ │ Pickle Files│   │ │ │ Report Templates│   │
│  └─────────────────┘  │ │ └─────────────┘   │ │ └─────────────────┘   │
│  ┌─────────────────┐  │ │ ┌─────────────┐   │ │                       │
│  │ Predictions     │  │ │ │ CSV Data    │   │ │                       │
│  └─────────────────┘  │ │ └─────────────┘   │ │                       │
└───────────────────────┘ └───────────────────┘ └───────────────────────┘
```

## Data Flow

```
┌───────────┐     1. Input Symptoms      ┌───────────┐      2. Process     ┌───────────┐
│           │ ─────────────────────────► │           │ ──────────────────► │           │
│   User    │                            │   Flask   │                     │ ML Model  │
│           │ ◄───────────────────────── │   App     │ ◄────────────────── │           │
└───────────┘     5. Display Results     └───────────┘    3. Return Pred.  └───────────┘
                                               │                                   │
                                               │                                   │
                                               ▼                                   ▼
                                         ┌───────────┐                      ┌───────────┐
                                         │ Report    │                      │ Data      │
                                         │ Generator │                      │ Storage   │
                                         └───────────┘                      └───────────┘
```

## Technology Stack

### Presentation Layer
- HTML/CSS
- JavaScript
- Bootstrap
- jQuery

### Application Layer
- Python
- Flask
- Jinja2
- pdfkit

### Data Layer
- SQLite (User Database)
- Pickle (ML Model Storage)
- CSV Files (Training Data)

### Machine Learning
- Scikit-learn
- Multinomial Naive Bayes
- NumPy & Pandas

## Key Features

1. **User Authentication & Management**
   - Role-based access control
   - Admin and regular user accounts
   - Secure password hashing

2. **Symptom Analysis & Disease Prediction**
   - Interactive symptom selection
   - Real-time symptom search
   - Machine learning prediction algorithm
   - Confidence score calculation

3. **Reporting System**
   - PDF report generation
   - Patient diagnosis records
   - Exportable medical information

4. **Admin Controls**
   - User management
   - System settings
   - Database management
   - Model retraining capability 