# MODEL
from dotenv import load_dotenv
load_dotenv()
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool



os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash',api_key = os.getenv('GOOGLE_API_KEY'))

# response  = model.stream("tell me about recent india and america tariff news")

# for chunk in model.stream("tell me about recent india and america tariff news"):
#     print(chunk.content,flush=True)


# --------------------------------------------------------------------------------------------
##TOOLS
import pandas as pd
df = pd.read_csv("products.csv")
@tool
def Search_Product_Tool(Query:str):
    """search product details by name or brand"""
    result = df[df['product_name'].str.contains(Query,case=False,na=False) | 
                df['brand'].str.contains(Query,case=False,na=False)]
    
    if result.empty:
        return"product not found"
    return result.to_string(index=False)

@tool
def billing_tool(order:str):
    """
    calculate total bill
    Input format: product_name:quantity, brand:quantity
    Example: Ceiling Fan|Havells:2, LED Bulb|Philips:4
    """
    total = 0
    items = order.split(",")

    for item in items:
        name_brand,qty = item.split(":")
        name ,brand= name_brand.split("|") # strip is used to remvoe extra spaces
        name = name.strip()
        brand = brand.strip()
        qty = int(qty.strip())

        product = df[
            (df['product_name'].str.contains(name,case=False)) &
            (df['brand'].str.contains(brand,case=False))
        ]
   
        if not product.empty:
            price= int(product.iloc[0]['price'])
            total += price * qty
        else:
            return f"{name} - {brand} not found"

    
    return f"Total bill Amount :- {total}"

@tool
def add_products(input_new:str):
    """
    recommended products to add in inventory"""

    products = df[df["category"].str.contains(input_new, case=False)]
    if products.empty:
        return "no products available in this cateogory"
    
    cheapest = products.sort_values("price").head(2)
    return cheapest.to_string(index=False)
    

# ---------------------------------------------------------------------------------------------------------------
# AGENTS
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[Search_Product_Tool, add_products, billing_tool],
    system_prompt="you are my assitant for my electricals shop",
)
agent


response = agent.invoke({
    "messages": [
        {"role": "user", "content": "Calculate total for Ceiling Fan|Bajaj:2,Wire1MM|RR:4, Wire1.5MM|RR:3, LED Bulb|Wipro:3"}
    ]
})

print(response["messages"][-1].content)
