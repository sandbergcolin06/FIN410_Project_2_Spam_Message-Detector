import pandas as pd
#function to pull "ham"/"spam" and row text from a line
def pull_data(line):
    key = ''
    text = ''
    if "ham" in line:
        key = 'ham'
        text = line.replace('ham', '').strip()
    elif "spam" in line:
        key = "spam"
        text = line.replace('spam', '').strip()
    return (key, text)
#open file and iterate by line

y_list = []
x_list = []
with open("SMSSpamCollection", "r", encoding="utf-8") as file:
    for line in file:
        # .strip() removes trailing whitespaces and the newline character (\n)
        raw_line = line.strip()
        #print(pull_data(raw_line))
        x, y = pull_data(raw_line)
        y_list.append(y)
        x_list.append(x)
clean_data = pd.DataFrame()
clean_data['Spam?'] = x_list
clean_data['Text'] = y_list
#export to csv
clean_data.to_csv('spam_clean.csv', index='False')
#show data
#print(clean_data)

    
    

