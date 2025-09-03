import praw
import pandas as pd
import config
import os
import time

def collect_data(subreddit_name, limit=200):
    """
    Connects to Reddit, fetches posts from a specified subreddit,
    and returns a list of dictionaries with post data.
    """
    reddit = praw.Reddit(
        client_id=config.CLIENT_ID,
        client_secret=config.CLIENT_SECRET,
        user_agent=config.USER_AGENT
    )

    data = []
    subreddit = reddit.subreddit(subreddit_name)
    print(f"Collecting data from r/{subreddit_name}...")

    # We will get a mix of top posts and new posts
    posts = list(subreddit.new(limit=limit // 2)) + list(subreddit.top(limit=limit // 2))

    for post in posts:
        # Check if the post has a valid image URL or is a self-post
        has_image = post.url.endswith(('.jpg', '.png', '.jpeg'))
        is_text_post = post.is_self

        if has_image or is_text_post:
             data.append({
                'post_id': post.id,
                'title': post.title,
                'text': post.selftext,
                'image_url': post.url if has_image else None
            })
    
    time.sleep(1)
    return data

def main():
    """
    Main function to run the data collection process and save to a CSV file.
    """
    # Use a wider range of subreddits to get a more balanced dataset
    subreddits_to_collect = ['wholesomememes', 'confessions', 'publicfreakout', 'memes', 'pics', 'askreddit']
    all_data = []

    for subreddit_name in subreddits_to_collect:
        posts = collect_data(subreddit_name, limit=200) 
        all_data.extend(posts)

    df = pd.DataFrame(all_data)

    output_path = 'reddit_data.csv'
    
    # --- NEW CODE: Append data instead of overwriting ---
    # If the file already exists, load it and append the new data
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        df = pd.concat([existing_df, df], ignore_index=True)
        # Drop duplicates in case some posts were collected twice
        df.drop_duplicates(subset=['post_id'], inplace=True)

    df.to_csv(output_path, index=False)
    print(f"\nData collection complete! Saved {len(df)} posts to {output_path}")

if __name__ == "__main__":
    main()
