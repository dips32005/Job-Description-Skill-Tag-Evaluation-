import pandas as pd

# Run: python evaluation_reproducibility.py
# Place both supplied CSV files in the same directory as this script.
jobs = pd.read_csv("job-descriptions-tagged.csv")
skills = set(pd.read_csv("skill-list.csv")["skill"])

# Manual annotations from the supplied descriptions.
required = {'JD001': ['Python', 'Statistics', 'Microsoft Excel'], 'JD002': ['React', 'TypeScript', 'CSS', 'JavaScript'], 'JD003': ['Docker', 'REST APIs', 'PostgreSQL', 'Node.js', 'Git'], 'JD004': ['Content Writing', 'Research', 'WordPress'], 'JD005': ['Canva', 'Email Marketing', 'Copywriting', 'Google Analytics'], 'JD006': ['Wireframing', 'User Research', 'Figma', 'Design Systems'], 'JD007': ['Financial Modelling', 'Microsoft Excel', 'Accounting', 'GST'], 'JD008': ['PyTorch', 'Python', 'SQL', 'Machine Learning', 'Statistics'], 'JD009': ['Customer Support', 'Microsoft Excel', 'Written English'], 'JD010': ['Recruiting', 'Interviewing', 'HR Operations'], 'JD011': ['Data Cleaning', 'SQL', 'Tableau', 'Microsoft Excel', 'Power BI'], 'JD012': ['CSS', 'TypeScript', 'Git'], 'JD013': ['Node.js', 'PostgreSQL', 'Python'], 'JD014': ['Research', 'SEO', 'Content Writing'], 'JD015': ['Email Marketing', 'Copywriting', 'Google Analytics', 'Canva'], 'JD016': ['Prototyping', 'Figma', 'Design Systems'], 'JD017': ['Tally', 'Accounting', 'Financial Modelling'], 'JD018': ['Machine Learning', 'Pandas', 'SQL', 'PyTorch'], 'JD019': ['Microsoft Excel', 'Customer Support', 'Written English'], 'JD020': ['Recruiting', 'Microsoft Excel', 'Interviewing'], 'JD021': ['SQL', 'Tableau', 'Data Cleaning', 'Statistics'], 'JD022': ['TypeScript', 'CSS', 'React', 'HTML', 'JavaScript'], 'JD023': ['Python', 'Docker', 'Node.js', 'REST APIs'], 'JD024': ['WordPress', 'Copy Editing', 'SEO'], 'JD025': ['Canva', 'Google Analytics', 'Email Marketing'], 'JD026': ['Wireframing', 'Design Systems', 'Figma'], 'JD027': ['GST', 'Accounting', 'Tally', 'Financial Modelling'], 'JD028': ['Machine Learning', 'Pandas', 'PyTorch'], 'JD029': ['Microsoft Excel', 'Written English', 'Zendesk'], 'JD030': ['Microsoft Excel', 'HR Operations', 'Recruiting'], 'JD031': ['Data Cleaning', 'Microsoft Excel', 'Python', 'Statistics'], 'JD032': ['React', 'HTML', 'JavaScript', 'Git'], 'JD033': ['Python', 'Node.js', 'PostgreSQL', 'Git'], 'JD034': ['WordPress', 'Research', 'Content Writing'], 'JD035': ['Email Marketing', 'Google Analytics', 'Copywriting', 'Canva'], 'JD036': ['User Research', 'Figma', 'Wireframing'], 'JD037': ['Financial Modelling', 'Tally', 'Accounting'], 'JD038': ['Pandas', 'SQL', 'Python', 'PyTorch', 'Statistics'], 'JD039': ['Microsoft Excel', 'Customer Support', 'Written English'], 'JD040': ['Recruiting', 'Interviewing', 'Microsoft Excel'], 'JD041': ['Power BI', 'Data Cleaning', 'Microsoft Excel'], 'JD042': ['JavaScript', 'React', 'Git'], 'JD043': ['REST APIs', 'PostgreSQL', 'Node.js'], 'JD044': ['SEO', 'Content Writing', 'Copy Editing'], 'JD045': ['Copywriting', 'Email Marketing', 'Social Media Marketing'], 'JD046': ['User Research', 'Design Systems', 'Figma', 'Prototyping'], 'JD047': ['Tally', 'Financial Modelling', 'GST', 'Microsoft Excel'], 'JD048': ['Pandas', 'Python', 'Machine Learning', 'SQL', 'Statistics'], 'JD049': ['Microsoft Excel', 'Customer Support', 'Written English'], 'JD050': ['HR Operations', 'Microsoft Excel', 'Recruiting']}
optional = {'JD001': ['Data Cleaning'], 'JD002': ['HTML'], 'JD003': ['Python'], 'JD004': ['SEO'], 'JD005': ['Social Media Marketing'], 'JD006': ['Prototyping'], 'JD007': ['Tally'], 'JD008': ['Pandas'], 'JD009': ['Zendesk'], 'JD010': ['Microsoft Excel'], 'JD011': ['Python'], 'JD012': ['HTML'], 'JD013': ['Docker'], 'JD014': ['WordPress'], 'JD015': ['Social Media Marketing'], 'JD016': ['Wireframing'], 'JD017': ['GST'], 'JD018': ['Statistics'], 'JD019': ['Zendesk'], 'JD020': ['HR Operations'], 'JD021': ['Python'], 'JD022': ['Git'], 'JD023': ['PostgreSQL'], 'JD024': ['Research'], 'JD025': ['Social Media Marketing'], 'JD026': ['Prototyping'], 'JD027': ['Microsoft Excel'], 'JD028': ['Python'], 'JD029': ['Customer Support'], 'JD030': ['Interviewing'], 'JD031': ['SQL'], 'JD032': ['CSS'], 'JD033': ['REST APIs'], 'JD034': ['SEO'], 'JD035': ['Social Media Marketing'], 'JD036': ['Design Systems'], 'JD037': ['GST'], 'JD038': ['Machine Learning'], 'JD039': ['Zendesk'], 'JD040': ['HR Operations'], 'JD041': ['SQL'], 'JD042': ['CSS'], 'JD043': ['Git'], 'JD044': ['Research'], 'JD045': ['Canva'], 'JD046': ['Wireframing'], 'JD047': ['Accounting'], 'JD048': ['PyTorch'], 'JD049': ['Zendesk'], 'JD050': ['Interviewing']}
aliases = {
    "Node": "Node.js", "API": "REST APIs", "Postgres": "PostgreSQL",
    "Excel": "Microsoft Excel", "JS": "JavaScript",
    "Financial Modeling": "Financial Modelling", "ML": "Machine Learning",
    "Social Media": "Social Media Marketing"
}

tp = fp = fn = optional_predicted = optional_missed = 0
for row in jobs.itertuples():
    jid = row.jd_id
    predicted_raw = [x.strip() for x in row.model_tags.split(";") if x.strip()]
    predicted = {aliases.get(x, x) for x in predicted_raw}
    req, opt = set(required[jid]), set(optional[jid])
    tp += len(predicted & req)
    fp += sum(1 for x in predicted if x not in req and x not in opt)
    fn += len(req - predicted)
    optional_predicted += len(predicted & opt)
    optional_missed += len(opt - predicted)

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
print({"TP": tp, "FP": fp, "FN": fn, "precision": precision,
       "recall": recall, "F1": f1,
       "optional_matches": optional_predicted,
       "optional_not_tagged": optional_missed})
