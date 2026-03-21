"""
notebooks/feature_engineering.py
---------------------------------
Structured feature extraction for resume classification.

Extracts domain-specific numeric features that complement semantic embeddings:
- Years of experience mentioned
- Education level indicators (PhD, Masters, Bachelors)
- Technical skill counts
- Soft skill counts
- Action verb counts (strong resume indicators)
- Section structure indicators

Usage:
    from feature_engineering import extract_structured_features
    
    features = extract_structured_features("Resume text here...")
    # Returns: {'years_mentioned': 2, 'has_phd': 0, ...}
"""

import re
from typing import Dict, List


# ─── Domain Vocabulary ────────────────────────────────────────────────────────

TECHNICAL_SKILLS = [
    # Programming languages
    'python', 'java', 'javascript', 'typescript', 'c++', 'cplusplus', 'csharp', 'c#',
    'ruby', 'php', 'swift', 'kotlin', 'go', 'golang', 'rust', 'scala', 'perl', 'r',
    
    # Web technologies
    'react', 'angular', 'vue', 'nodejs', 'express', 'django', 'flask', 'spring',
    'asp.net', 'aspnet', 'html', 'css', 'sass', 'bootstrap', 'tailwind',
    
    # Databases
    'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'oracle', 'cassandra',
    'dynamodb', 'elasticsearch', 'sqlite',
    
    # Cloud & DevOps
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'gitlab', 'github',
    'terraform', 'ansible', 'ci/cd', 'devops',
    
    # Data & ML
    'machine learning', 'ml', 'deep learning', 'tensorflow', 'pytorch', 'keras',
    'scikit-learn', 'scikitlearn', 'pandas', 'numpy', 'spark', 'hadoop', 'tableau',
    'powerbi', 'data science', 'analytics', 'statistics',
    
    # Tools & Frameworks
    'git', 'linux', 'bash', 'api', 'rest', 'graphql', 'microservices', 'agile',
    'scrum', 'jira', 'confluence'
]

SOFT_SKILLS = [
    'leadership', 'communication', 'teamwork', 'collaboration', 'problem solving',
    'problem-solving', 'critical thinking', 'analytical', 'management', 'strategic',
    'planning', 'organization', 'time management', 'creativity', 'innovation',
    'adaptability', 'flexibility', 'interpersonal', 'presentation', 'negotiation'
]

ACTION_VERBS = [
    # Achievement verbs
    'achieved', 'accomplished', 'delivered', 'exceeded', 'improved', 'increased',
    'reduced', 'saved', 'optimized', 'enhanced', 'maximized', 'minimized',
    
    # Leadership verbs
    'led', 'managed', 'directed', 'supervised', 'coordinated', 'mentored',
    'trained', 'coached', 'facilitated', 'guided',
    
    # Technical verbs
    'developed', 'designed', 'implemented', 'built', 'created', 'engineered',
    'programmed', 'coded', 'architected', 'deployed', 'configured', 'integrated',
    
    # Analysis verbs
    'analyzed', 'evaluated', 'assessed', 'investigated', 'researched', 'identified',
    'diagnosed', 'tested', 'validated', 'measured'
]

EDUCATION_KEYWORDS = {
    'phd': ['phd', 'ph.d', 'doctorate', 'doctoral'],
    'masters': ['master', 'm.s.', 'msc', 'm.sc', 'mba', 'm.b.a', 'ma'],
    'bachelors': ['bachelor', 'b.s.', 'bsc', 'b.sc', 'ba', 'b.a', 'b.tech', 'b.e']
}

SECTION_HEADERS = [
    'experience', 'education', 'skills', 'projects', 'certifications',
    'achievements', 'summary', 'objective', 'publications', 'awards'
]


# ─── Feature Extraction ───────────────────────────────────────────────────────

def extract_structured_features(text: str) -> Dict[str, int]:
    """
    Extract numeric structured features from resume text.
    
    Args:
        text: Raw resume text (cleaned or uncleaned).
    
    Returns:
        Dictionary with numeric feature values:
        {
            'years_mentioned': int,
            'has_phd': 0 or 1,
            'has_masters': 0 or 1,
            'has_bachelors': 0 or 1,
            'tech_skill_count': int,
            'soft_skill_count': int,
            'action_verb_count': int,
            'section_count': int,
            'skill_density': float,
            'avg_sentence_length': float,
            'has_certifications': 0 or 1,
            'numeric_mentions': int
        }
    """
    if not text or not isinstance(text, str):
        return _empty_features()
    
    text_lower = text.lower()
    tokens = text_lower.split()
    sentences = re.split(r'[.!?]+', text)
    
    features = {}
    
    # 1. Years of experience mentioned
    # Patterns: "5 years", "3+ years", "10-15 years", "5 yrs"
    years_patterns = re.findall(r'\b(\d+)\+?\s*(?:years?|yrs?)\b', text_lower)
    features['years_mentioned'] = len(years_patterns)
    
    # 2. Education level indicators
    features['has_phd'] = 1 if any(kw in text_lower for kw in EDUCATION_KEYWORDS['phd']) else 0
    features['has_masters'] = 1 if any(kw in text_lower for kw in EDUCATION_KEYWORDS['masters']) else 0
    features['has_bachelors'] = 1 if any(kw in text_lower for kw in EDUCATION_KEYWORDS['bachelors']) else 0
    
    # 3. Technical skill mentions
    features['tech_skill_count'] = sum(1 for skill in TECHNICAL_SKILLS if skill in text_lower)
    
    # 4. Soft skill mentions
    features['soft_skill_count'] = sum(1 for skill in SOFT_SKILLS if skill in text_lower)
    
    # 5. Action verbs (strong resume indicators)
    features['action_verb_count'] = sum(1 for verb in ACTION_VERBS if verb in text_lower)
    
    # 6. Section structure (well-organized resume indicator)
    features['section_count'] = sum(1 for section in SECTION_HEADERS if section in text_lower)
    
    # 7. Skill density (skills per 100 words)
    total_skills = features['tech_skill_count'] + features['soft_skill_count']
    features['skill_density'] = round((total_skills / max(len(tokens), 1)) * 100, 2)
    
    # 8. Average sentence length (complexity indicator)
    non_empty_sentences = [s.strip() for s in sentences if s.strip()]
    if non_empty_sentences:
        avg_len = sum(len(s.split()) for s in non_empty_sentences) / len(non_empty_sentences)
        features['avg_sentence_length'] = round(avg_len, 2)
    else:
        features['avg_sentence_length'] = 0.0
    
    # 9. Certifications mentioned
    cert_keywords = ['certified', 'certification', 'certificate', 'license', 'credential']
    features['has_certifications'] = 1 if any(kw in text_lower for kw in cert_keywords) else 0
    
    # 10. Numeric mentions (years, percentages, metrics - quantifiable achievements)
    # Patterns: percentages, dollar amounts, counts
    numeric_patterns = re.findall(r'\b\d+[\d,]*\.?\d*\s*%|\$\d+[\d,]*|\b\d+[\d,]*\+?\b', text)
    features['numeric_mentions'] = len(numeric_patterns)
    
    return features


def _empty_features() -> Dict[str, int]:
    """Return zero-valued feature dict for empty/invalid inputs."""
    return {
        'years_mentioned': 0,
        'has_phd': 0,
        'has_masters': 0,
        'has_bachelors': 0,
        'tech_skill_count': 0,
        'soft_skill_count': 0,
        'action_verb_count': 0,
        'section_count': 0,
        'skill_density': 0.0,
        'avg_sentence_length': 0.0,
        'has_certifications': 0,
        'numeric_mentions': 0
    }


def extract_features_batch(texts: List[str]) -> List[Dict[str, int]]:
    """
    Extract structured features for a batch of resume texts.
    
    Args:
        texts: List of resume text strings.
    
    Returns:
        List of feature dicts (one per resume).
    """
    return [extract_structured_features(text) for text in texts]


# ─── Testing ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Example usage
    sample_resume = """
    Senior Software Engineer with 8 years of experience in Python, Java, and AWS.
    Led a team of 10 engineers to develop microservices architecture.
    Improved system performance by 40% and reduced costs by $50K annually.
    
    Education: Master's degree in Computer Science from MIT.
    Certifications: AWS Certified Solutions Architect, PMP.
    
    Skills: Python, Django, React, Docker, Kubernetes, PostgreSQL, machine learning.
    """
    
    features = extract_structured_features(sample_resume)
    print("Extracted Features:")
    for key, value in features.items():
        print(f"  {key:25s}: {value}")
