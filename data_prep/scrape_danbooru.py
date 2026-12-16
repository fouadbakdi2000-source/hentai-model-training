#!/usr/bin/env python3
"""
Danbooru Dataset Scraper for Anime/Hentai Training
Scrapes images and tags from Danbooru for training datasets
"""

import argparse
import os
import sys
import time
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm
from PIL import Image


class DanbooruScraper:
    """Scraper for Danbooru API"""
    
    def __init__(
        self,
        username: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: str = "https://danbooru.donmai.us",
        rate_limit: float = 1.0
    ):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        
        if username and api_key:
            self.session.auth = (username, api_key)
        
        self.session.headers.update({
            'User-Agent': 'HentaiModelTraining/1.0 (https://github.com/fouadbakdi2000-source/hentai-model-training)'
        })
        
        self.rate_limit = rate_limit
        self.last_request = 0
    
    def _rate_limited_request(self, method: str, url: str, **kwargs) -> requests.Response:
        """Make rate-limited request"""
        elapsed = time.time() - self.last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        
        response = self.session.request(method, url, **kwargs)
        self.last_request = time.time()
        
        response.raise_for_status()
        return response
    
    def search_posts(
        self,
        tags: str,
        limit: int = 100,
        page: int = 1,
        min_score: Optional[int] = None
    ) -> List[Dict]:
        """Search for posts with given tags"""
        params = {
            'tags': tags,
            'limit': min(limit, 200),  # Danbooru max is 200
            'page': page
        }
        
        if min_score:
            params['tags'] += f' score:>={min_score}'
        
        url = f"{self.base_url}/posts.json"
        response = self._rate_limited_request('GET', url, params=params)
        return response.json()
    
    def get_post(self, post_id: int) -> Dict:
        """Get single post details"""
        url = f"{self.base_url}/posts/{post_id}.json"
        response = self._rate_limited_request('GET', url)
        return response.json()
    
    def download_image(self, url: str, save_path: Path) -> bool:
        """Download image from URL"""
        try:
            response = self._rate_limited_request('GET', url, stream=True)
            response.raise_for_status()
            
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Verify image
            try:
                with Image.open(save_path) as img:
                    img.verify()
            except:
                save_path.unlink(missing_ok=True)
                return False
            
            return True
        except Exception as e:
            print(f"Failed to download {url}: {e}")
            return False


def scrape_danbooru(
    tags: str,
    output_dir: str,
    count: int = 1000,
    min_score: int = 10,
    min_resolution: int = 512,
    max_workers: int = 4,
    username: Optional[str] = None,
    api_key: Optional[str] = None,
    rate_limit: float = 1.0
):
    """Main scraping function"""
    
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    captions_dir = output_path / "captions"
    images_dir.mkdir(parents=True, exist_ok=True)
    captions_dir.mkdir(parents=True, exist_ok=True)
    
    scraper = DanbooruScraper(username, api_key, rate_limit=rate_limit)
    
    print(f"Scraping Danbooru for tags: {tags}")
    print(f"Target count: {count}")
    print(f"Min score: {min_score}")
    print(f"Min resolution: {min_resolution}px")
    print(f"Output: {output_dir}")
    
    downloaded = 0
    page = 1
    failed = 0
    
    with tqdm(total=count, desc="Downloading") as pbar:
        while downloaded < count:
            try:
                posts = scraper.search_posts(
                    tags=tags,
                    limit=min(200, count - downloaded),
                    page=page,
                    min_score=min_score
                )
                
                if not posts:
                    print("No more posts found")
                    break
                
                # Filter posts
                valid_posts = []
                for post in posts:
                    # Check file type
                    if post.get('file_ext') not in ['jpg', 'jpeg', 'png', 'webp']:
                        continue
                    
                    # Check resolution
                    width = post.get('image_width', 0)
                    height = post.get('image_height', 0)
                    if width < min_resolution or height < min_resolution:
                        continue
                    
                    # Check if already downloaded
                    file_hash = hashlib.md5(str(post['id']).encode()).hexdigest()[:16]
                    ext = post.get('file_ext', 'jpg')
                    img_path = images_dir / f"{file_hash}.{ext}"
                    caption_path = captions_dir / f"{file_hash}.txt"
                    
                    if img_path.exists() and caption_path.exists():
                        continue
                    
                    valid_posts.append(post)
                
                if not valid_posts:
                    page += 1
                    continue
                
                # Download images
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {}
                    for post in valid_posts:
                        if downloaded >= count:
                            break
                        
                        file_url = post.get('file_url') or post.get('large_file_url') or post.get('preview_file_url')
                        if not file_url:
                            continue
                        
                        file_hash = hashlib.md5(str(post['id']).encode()).hexdigest()[:16]
                        ext = post.get('file_ext', 'jpg')
                        img_path = images_dir / f"{file_hash}.{ext}"
                        caption_path = captions_dir / f"{file_hash}.txt"
                        
                        futures[executor.submit(scraper.download_image, file_url, img_path)] = (
                            post, img_path, caption_path
                        )
                    
                    for future in as_completed(futures):
                        post, img_path, caption_path = futures[future]
                        
                        if future.result():
                            # Save caption (tags)
                            tags_list = post.get('tag_string', '').split()
                            # Filter to general, character, copyright, artist tags
                            tag_categories = post.get('tag_string_general', '')
                            char_tags = post.get('tag_string_character', '')
                            copyright_tags = post.get('tag_string_copyright', '')
                            artist_tags = post.get('tag_string_artist', '')
                            
                            all_tags = []
                            for cat in [artist_tags, copyright_tags, char_tags, tag_categories]:
                                if cat:
                                    all_tags.extend(cat.split())
                            
                            caption = ", ".join(all_tags)
                            
                            with open(caption_path, 'w', encoding='utf-8') as f:
                                f.write(caption)
                            
                            downloaded += 1
                            pbar.update(1)
                        else:
                            failed += 1
                            img_path.unlink(missing_ok=True)
                
                page += 1
                
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:
                    print("Rate limited, waiting...")
                    time.sleep(60)
                else:
                    print(f"HTTP error: {e}")
                    break
            except Exception as e:
                print(f"Error: {e}")
                break
    
    print(f"\nCompleted: {downloaded} downloaded, {failed} failed")
    return downloaded


def main():
    parser = argparse.ArgumentParser(description="Scrape Danbooru for training data")
    parser.add_argument("--tags", type=str, required=True, help="Tags to search for (e.g., '1girl, solo, explicit')")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--count", type=int, default=1000, help="Number of images to download")
    parser.add_argument("--min-score", type=int, default=10, help="Minimum post score")
    parser.add_argument("--min-resolution", type=int, default=512, help="Minimum image resolution")
    parser.add_argument("--max-workers", type=int, default=4, help="Max concurrent downloads")
    parser.add_argument("--username", type=str, help="Danbooru username")
    parser.add_argument("--api-key", type=str, help="Danbooru API key")
    parser.add_argument("--rate-limit", type=float, default=1.0, help="Requests per second")
    
    args = parser.parse_args()
    
    scrape_danbooru(
        tags=args.tags,
        output_dir=args.output,
        count=args.count,
        min_score=args.min_score,
        min_resolution=args.min_resolution,
        max_workers=args.max_workers,
        username=args.username,
        api_key=args.api_key,
        rate_limit=args.rate_limit
    )


if __name__ == "__main__":
    main()
